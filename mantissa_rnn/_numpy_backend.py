"""The numpy backend of mantissa-nn, plus the functions the engine has for this
package. Same signatures, same results; the tests hold one against the other.
"""
import numpy as np

from mantissa_nn._numpy_backend import *  # noqa: F401,F403
from mantissa_nn._numpy_backend import IDENTITY, RELU, TANH  # noqa: F401


def rnn_forward(W, b, X, h0, H, steps, n, d, u):
    h = h0
    for t in range(steps):
        np.matmul(np.concatenate([X[t], h], axis=1), W.T, out=H[t])
        H[t] += b
        h = np.tanh(H[t], out=H[t])
    return H


def rnn_backward(W, X, h0, H, dH, dW, db, dX, steps, n, d, u):
    dZ = 1 - H * H                               # tanh'(z)
    later = 0
    for t in range(steps - 1, -1, -1):
        dZ[t] *= dH[t] + later
        din = dZ[t] @ W                          # gradient of [x[t], h[t-1]]
        later = din[:, d:]
        if dX is not None:
            dX[t] = din[:, :d]
    joined = np.concatenate([X, np.concatenate([h0[None], H[:-1]])], axis=2)
    np.matmul(dZ.reshape(-1, u).T, joined.reshape(-1, d + u), out=dW)
    dZ.sum(axis=(0, 1), out=db)


def embedding_backward(ids, dY, dW, n, rows, dim):
    dW[...] = 0
    # add.at is four times faster over single numbers than over rows
    at = (ids.reshape(-1, 1) * dim + np.arange(dim)).ravel()
    np.add.at(dW.reshape(-1), at, dY.reshape(-1))
    return dW
