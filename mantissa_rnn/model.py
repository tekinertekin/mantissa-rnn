"""Language model: predict the next token from everything before it.

Training follows Mikolov et al. (2010) and the usual practice since: the text is
cut into ``batch_size`` parallel streams, each stream is read ``seq_len`` tokens
at a time, the hidden state is carried from one piece to the next and gradients
stop at the border. The norm of the whole gradient is clipped (Pascanu, Mikolov &
Bengio, 2013); it is the guard against a single bad step.
"""
from __future__ import annotations

import math

import numpy as np

from mantissa_nn._engine import engine
from mantissa_nn.batches import check_diverged
from mantissa_nn.layers import Dense, share_scratch
from mantissa_nn.optim import make_optimizer

from . import _numpy_backend
from .layers import RNN, Embedding

__all__ = ["LanguageModel"]


class LanguageModel:
    """Embedding -> one or more RNN layers -> Dense logits over the vocabulary.

    Parameters
    ----------
    vocab : int
        Number of different tokens; ids run from 0 to vocab - 1.
    embed_dim, units : int
    layers : int
        How many RNN layers are stacked.
    seed : int
        Seeds the weights. Training itself draws nothing: the text is read in
        order.
    backend : {"mantissa", "numpy"}

    ``history_["loss"]`` holds the mean loss per epoch in nats per token.

    A subclass may put another recurrent layer in ``cell``, with the functions it
    needs in ``numpy_backend``; mantissa-gru does.
    """

    cell = RNN
    numpy_backend = _numpy_backend

    def __init__(self, vocab: int, embed_dim: int = 64, units: int = 256,
                 layers: int = 1, seed: int = 0, backend: str = "mantissa"):
        if backend == "mantissa":
            self._backend = engine().session()
        elif backend == "numpy":
            self._backend = self.numpy_backend
        else:
            raise ValueError(f"backend must be 'mantissa' or 'numpy', got {backend!r}")
        if layers < 1:
            raise ValueError(f"layers must be at least 1, got {layers}")
        self.backend, self.vocab = backend, int(vocab)
        self.layers = [Embedding(vocab, embed_dim),
                       *(self.cell(units) for _ in range(layers)), Dense(vocab)]
        rng = np.random.default_rng(seed)
        shape = ()
        for layer in self.layers:
            shape = layer.build(shape, rng)
        share_scratch(self.layers)

    def param_count(self) -> int:
        return sum(layer.param_count() for layer in self.layers)

    def reset_state(self) -> None:
        for layer in self.layers[1:-1]:
            layer.reset_state()

    # -- training ---------------------------------------------------------------

    def fit(self, tokens, epochs: int = 1, batch_size: int = 32, seq_len: int = 64,
            lr: float = 0.008, clip: float = 1.0, optimizer: str = "adam",
            momentum: float = 0.0, verbose: bool = False, ramp: bool = True):
        """Train on one long sequence of token ids. clip=0 turns clipping off.

        ramp: raise lr over the first 5% of the steps and lower it to 0 over the
        second half. Without it a smaller lr is better, 0.002 to 0.004 for Adam."""
        X, Y = self._streams(tokens, batch_size)
        steps, n = X.shape
        self.history_ = {"loss": []}
        dlogits = np.empty((min(int(seq_len), steps) * n, self.vocab), np.float32)

        pieces = -(-steps // int(seq_len))
        opt = make_optimizer(optimizer, self.layers, lr, momentum,
                             int(epochs) * pieces if ramp else None)
        for epoch in range(int(epochs)):
            self.reset_state()
            total = 0.0
            for start in range(0, steps, int(seq_len)):
                x, y = X[start:start + seq_len], Y[start:start + seq_len].reshape(-1)
                logits = self._forward(x, train=True)
                grad = dlogits[:len(y)]
                total += len(y) * self._backend.softmax_xent(logits, y, grad, len(y),
                                                             self.vocab)
                self._backward(grad, x.shape)
                if clip:
                    self._clip_gradients(clip)
                opt.step(self._backend)
            check_diverged(total, self.layers, lr)
            self.history_["loss"].append(total / X.size)
            if verbose:
                print(f"epoch {epoch + 1}/{epochs}  loss {self.history_['loss'][-1]:.4f}")
        opt.close()
        self.reset_state()
        return self

    def _forward(self, x, train: bool):
        out = x
        for layer in self.layers[:-1]:
            out = layer.forward(out, self._backend, train)
        return self.layers[-1].forward(out.reshape(x.size, -1), self._backend, train)

    def _backward(self, dlogits, shape) -> None:
        grad = self.layers[-1].backward(dlogits, self._backend).reshape(shape + (-1,))
        for layer in reversed(self.layers[:-1]):
            grad = layer.backward(grad, self._backend)

    def _clip_gradients(self, limit: float) -> None:
        grads = [getattr(layer, "d" + name) for layer in self.layers
                 for name in layer.params]
        norm = math.sqrt(sum(float(np.vdot(g, g)) for g in grads))
        if norm > limit:
            for g in grads:
                g *= limit / norm

    # -- use --------------------------------------------------------------------

    def loss(self, tokens, batch_size: int = 32) -> float:
        """Mean loss on a text, in nats per token. The text is read as
        ``batch_size`` streams that each start from an empty state."""
        X, Y = self._streams(tokens, batch_size)
        self.reset_state()
        total = 0.0
        for start in range(0, len(X), 64):
            x, y = X[start:start + 64], Y[start:start + 64].reshape(-1)
            logits = self._forward(x, train=False)
            total += len(y) * self._backend.softmax_xent(logits, y, np.empty_like(logits),
                                                         len(y), self.vocab)
        self.reset_state()
        return total / X.size

    def generate(self, prompt, length: int, temperature: float = 1.0, seed: int = 0):
        """Continue ``prompt`` by ``length`` sampled tokens. A low temperature
        sticks to the likely ones; 0 always takes the likeliest."""
        if len(prompt) == 0:
            raise ValueError("prompt must hold at least one token")
        prompt = self._check(prompt)
        rng = np.random.default_rng(seed)
        self.reset_state()
        out = np.empty(int(length), dtype=np.int32)
        for start in range(0, len(prompt), 64):
            logits = self._forward(prompt[start:start + 64, None], train=False)[-1]
        for i in range(len(out)):
            if temperature > 0:
                # argmax over logits + Gumbel noise samples from the softmax
                scores = logits / temperature + rng.gumbel(size=self.vocab)
            else:
                scores = logits
            out[i] = scores.argmax()
            logits = self._forward(out[i:i + 1, None], train=False)[-1]
        self.reset_state()
        return out

    # -- internals ----------------------------------------------------------------

    def _check(self, tokens):
        tokens = np.asarray(tokens)
        if tokens.ndim != 1 or tokens.dtype.kind not in "iu":
            raise ValueError("tokens must be a flat array of integers")
        if tokens.size and (tokens.min() < 0 or tokens.max() >= self.vocab):
            raise ValueError(f"token ids must lie in [0, {self.vocab}); "
                             f"got range [{tokens.min()}, {tokens.max()}]")
        return tokens.astype(np.int32, copy=False)

    def _streams(self, tokens, batch_size):
        """(inputs, targets), both (steps, batch), one stream per column. The
        few tokens that do not fill every stream are left out."""
        tokens = self._check(tokens)
        n = int(batch_size)
        steps = (len(tokens) - 1) // n if n > 0 else 0
        if steps < 1:
            raise ValueError(f"{len(tokens)} tokens cannot fill {batch_size} streams")
        text = np.empty((steps + 1, n), np.int32)
        text[:-1] = tokens[:n * steps].reshape(n, steps).T
        text[-1] = tokens[steps:n * steps + 1:steps]
        return text[:-1], text[1:]
