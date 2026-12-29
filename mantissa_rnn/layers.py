"""Embedding and RNN, on the Layer contract of mantissa-nn.

Sequences are time-major: ``(steps, batch, features)``. A step is then one
contiguous block, which is what the engine wants, and all steps together are one
batch of ``steps * batch`` rows.
"""
from __future__ import annotations

import numpy as np

from mantissa_nn.layers import Layer, Scratch

from ._numpy_backend import IDENTITY

__all__ = ["Embedding", "RNN"]


class Embedding(Layer):
    """Token ids (steps, batch) -> vectors (steps, batch, dim): row lookup."""

    params = ("W",)

    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.vocab, self.dim = int(vocab), int(dim)

    def build(self, in_shape, rng):
        self.in_shape = tuple(in_shape)
        self.out_shape = (self.dim,)
        self.W = rng.normal(0.0, 1.0, (self.vocab, self.dim)).astype(np.float32)
        self.dW = np.zeros_like(self.W)
        return self.out_shape

    def forward(self, ids, backend, train: bool = True):
        if ids.size and (ids.min() < 0 or ids.max() >= self.vocab):
            raise ValueError(f"token ids must lie in [0, {self.vocab}); "
                             f"got range [{ids.min()}, {ids.max()}]")
        self._X = np.ascontiguousarray(ids, dtype=np.int32) if train else None
        out = (self._y if train else self._infer).get(ids.shape + self.out_shape)
        return np.take(self.W, ids, axis=0, out=out, mode="clip")

    def backward(self, dY, backend, need_dx: bool = False):
        backend.embedding_backward(self._X, np.ascontiguousarray(dY), self.dW, self._X.size,
                                   self.vocab, self.dim)
        return None


class RNN(Layer):
    """The simple recurrent network of Elman (1990):

        h[t] = tanh(W @ [x[t], h[t-1]] + b)

    W holds the input weights and the recurrent weights side by side, so a step
    is a single dense forward pass over the concatenated input. The last state is
    kept and starts the next call; :meth:`reset_state` clears it.

    Backward is backpropagation through time (Werbos, 1990) over the steps of the
    last forward call. Nothing flows into earlier calls: that is the truncated
    form of Williams & Peng (1990).

    Initialization: Glorot uniform for the input weights, a random orthogonal
    matrix for the recurrent ones (Saxe, McClelland & Ganguli, 2014), zero biases.
    """

    params = ("W", "b")

    def __init__(self, units: int):
        super().__init__()
        self.units = int(units)
        self._in = Scratch()

    def build(self, in_shape, rng):
        self.in_shape = tuple(in_shape)
        (d,), u = self.in_shape, self.units
        limit = np.sqrt(6.0 / (d + u))
        Q, R = np.linalg.qr(rng.normal(size=(u, u)))
        self.W = np.empty((u, d + u), dtype=np.float32)
        self.W[:, :d] = rng.uniform(-limit, limit, (u, d))
        self.W[:, d:] = Q * np.sign(np.diag(R))          # uniform over rotations
        self.b = np.zeros(u, dtype=np.float32)
        self.dW, self.db = np.empty_like(self.W), np.empty_like(self.b)
        self.out_shape = (u,)
        self.reset_state()
        return self.out_shape

    def reset_state(self) -> None:
        self.state = None

    def forward(self, X, backend, train: bool = True):
        steps, n, d = X.shape
        u = self.units
        if self.state is None or len(self.state) != n:
            self.state = np.zeros((n, u), dtype=np.float32)
        joined = self._in.get((steps, n, d + u))
        H = (self._y if train else self._infer).get((steps, n, u))
        self._X = joined if train else None

        backend.rnn_forward(self.W, self.b, np.ascontiguousarray(X), self.state, joined, H,
                            steps, n, d, u)
        self.state[...] = H[-1]
        return H

    def backward(self, dY, backend, need_dx: bool = True):
        if self._X is None:
            raise RuntimeError("RNN.backward() needs a forward(train=True) first")
        steps, n, u = dY.shape
        d = self.in_shape[0]
        dX = self._dx.get((steps, n, d)) if need_dx else None
        H = self._y.get((steps, n, u))
        # dZ goes into the memory of H: nobody reads the states again
        dZ = backend.rnn_backward(self.W, H, np.ascontiguousarray(dY), H, dX, steps, n, d, u)
        # dW is a sum over samples and steps alike: one pass over all of them.
        backend.linear_backward_batch(self.W, self._X, dZ, dZ, self.dW, self.db, None,
                                      steps * n, u, d + u, IDENTITY)
        self._X = None                                   # H is gone: once per forward
        return dX
