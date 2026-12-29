"""The numpy backend of mantissa-nn, plus the functions the engine has for this
package. Same signatures, same results; the tests hold one against the other.
"""
import numpy as np

from mantissa_nn._numpy_backend import *  # noqa: F401,F403
from mantissa_nn._numpy_backend import IDENTITY, RELU, TANH  # noqa: F401


def rnn_forward(W, b, X, h0, joined, H, steps, n, d, u):
    joined[:, :, :d] = X
    h = h0
    for t in range(steps):
        joined[t, :, d:] = h
        np.matmul(joined[t], W.T, out=H[t])
        H[t] += b
        h = np.tanh(H[t], out=H[t])
    return H


def rnn_backward(W, H, dH, dZ, dX, steps, n, d, u):
    np.multiply(H, H, out=dZ)
    np.subtract(1, dZ, out=dZ)                   # tanh'(z) = 1 - h^2
    later = 0
    for t in range(steps - 1, -1, -1):
        dZ[t] *= dH[t] + later
        din = dZ[t] @ W                          # gradient of [x[t], h[t-1]]
        later = din[:, d:]
        if dX is not None:
            dX[t] = din[:, :d]
    return dZ


def embedding_backward(ids, dY, dW, n, rows, dim):
    dW[...] = 0
    # add.at is four times faster over single numbers than over rows
    at = (ids.reshape(-1, 1) * dim + np.arange(dim)).ravel()
    np.add.at(dW.reshape(-1), at, dY.reshape(-1))
    return dW
