"""Embedding and RNN, on the Layer contract of mantissa-nn.

Sequences are time-major: ``(steps, batch, features)``. A step is then one
contiguous block, which is what the engine wants, and all steps together are one
batch of ``steps * batch`` rows.
"""
from __future__ import annotations

import numpy as np

from mantissa_nn import _numpy_backend as _ids
from mantissa_nn.layers import Layer, Scratch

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
        self._X = ids if train else None
        out = (self._y if train else self._infer).get(ids.shape + self.out_shape)
        return np.take(self.W, ids, axis=0, out=out, mode="clip")

    def backward(self, dY, backend, need_dx: bool = False):
        self.dW[...] = 0
        # add.at is four times faster over single numbers than over rows
        at = (self._X.reshape(-1, 1) * self.dim + np.arange(self.dim)).ravel()
        np.add.at(self.dW.reshape(-1), at, dY.reshape(-1))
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
        self._in, self._din = Scratch(), Scratch()
        self._steps = {}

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

    def _per_step(self, name, array):
        """array[0], array[1], ... as the same objects every time: the engine's
        Session finds a buffer's address by identity."""
        known = self._steps.get(name)
        if known is None or known[0] is not array:
            known = self._steps[name] = array, list(array)
        return known[1]

    def forward(self, X, backend, train: bool = True):
        steps, n, d = X.shape
        u = self.units
        if self.state is None or len(self.state) != n:
            self.state = np.zeros((n, u), dtype=np.float32)
        joined = self._in.get((steps, n, d + u))
        H = (self._y if train else self._infer).get((steps, n, u))
        self._X = joined if train else None

        joined[:, :, :d] = X
        h = self.state
        for step_in, step_out in zip(self._per_step("in", joined), self._per_step("out", H)):
            step_in[:, d:] = h
            backend.linear_forward_batch(self.W, step_in, self.b, None, step_out,
                                         n, u, d + u, _ids.TANH)
            h = step_out
        self.state[...] = h
        return H

    def backward(self, dY, backend, need_dx: bool = True):
        if self._X is None:
            raise RuntimeError("RNN.backward() needs a forward(train=True) first")
        steps, n, u = dY.shape
        d = self.in_shape[0]
        dZ = self._y.get((steps, n, u))                  # h, overwritten: nobody reads it again
        din = self._din.get((n, d + u))                  # one step at a time
        dX = self._dx.get((steps, n, d)) if need_dx else None
        np.multiply(dZ, dZ, out=dZ)
        np.subtract(1.0, dZ, out=dZ)                     # tanh'(z) = 1 - h^2
        slope = dZ

        WT = np.ascontiguousarray(self.W.T)
        dz_steps = self._per_step("out", dZ)
        for t in range(steps - 1, -1, -1):
            dh = dY[t] if t == steps - 1 else dY[t] + din[:, d:]
            slope[t] *= dh                               # now the gradient of z[t]
            backend.linear_forward_batch(WT, dz_steps[t], None, None, din,
                                         n, d + u, u, _ids.IDENTITY)
            if need_dx:
                dX[t] = din[:, :d]
        # dW is a sum over samples and steps alike: one pass over all of them.
        backend.linear_backward_batch(self.W, self._X, dZ, dZ, self.dW, self.db, None,
                                      steps * n, u, d + u, _ids.IDENTITY)
        self._X = None                                   # h is gone: once per forward
        return dX
