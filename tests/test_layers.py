import numpy as np
import pytest

from mantissa_nn._engine import engine
from mantissa_rnn import RNN, Embedding
from mantissa_rnn import _numpy_backend as B

ENGINE = engine().session()


def rnn(units=5, inputs=3, seed=0):
    layer = RNN(units)
    layer.build((inputs,), np.random.default_rng(seed))
    return layer


def sequence(steps=7, batch=4, inputs=3, seed=1):
    return np.random.default_rng(seed).normal(size=(steps, batch, inputs)).astype(np.float32)


@pytest.mark.parametrize("backend", [B, ENGINE])
def test_forward_is_the_recurrence(backend):
    layer, X = rnn(), sequence()
    H = layer.forward(X, backend)
    h = np.zeros((4, 5))
    for t in range(7):
        h = np.tanh(X[t] @ layer.W[:, :3].T + h @ layer.W[:, 3:].T + layer.b)
        np.testing.assert_allclose(H[t], h, atol=1e-6)


@pytest.mark.parametrize("backend", [B, ENGINE])
def test_gradients_match_differences(backend):
    """Every gradient of sum(G * H), against a float64 copy of the recurrence."""
    layer, X = rnn(), sequence()
    G = np.random.default_rng(2).normal(size=(7, 4, 5)).astype(np.float32)
    layer.forward(X, backend)
    dX = layer.backward(G, backend)

    def value(W, b, X):
        h, total = np.zeros((4, 5)), 0.0
        for t in range(7):
            h = np.tanh(np.concatenate([X[t], h], axis=1) @ W.T + b)
            total += (G[t] * h).sum()
        return total

    args = [a.astype(np.float64) for a in (layer.W, layer.b, X)]
    for arg, grad in zip(args, (layer.dW, layer.db, dX)):
        for at in np.ndindex(arg.shape):
            keep = arg[at]
            arg[at] = keep + 1e-5
            up = value(*args)
            arg[at] = keep - 1e-5
            down = value(*args)
            arg[at] = keep
            assert grad[at] == pytest.approx((up - down) / 2e-5, abs=1e-4)


def test_backward_leaves_the_states_alone():
    """So a second call gives the same gradients."""
    layer, X = rnn(), sequence()
    G = np.ones((7, 4, 5), np.float32)
    layer.forward(X, B)
    first = [layer.backward(G, B).copy(), layer.dW.copy(), layer.db.copy()]
    second = [layer.backward(G, B), layer.dW, layer.db]
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_the_state_carries_over():
    layer, X = rnn(), sequence(steps=10)
    whole = layer.forward(X, B).copy()
    layer.reset_state()
    first = layer.forward(X[:6], B).copy()
    second = layer.forward(X[6:], B, train=False)
    np.testing.assert_array_equal(np.concatenate([first, second]), whole)


def test_a_shorter_last_piece_uses_its_own_steps():
    layer, fresh, X = rnn(), rnn(), sequence(steps=9)
    G = np.ones((9, 4, 5), np.float32)
    layer.forward(X, B)
    layer.backward(G, B)
    for each in (layer, fresh):
        each.reset_state()
        each.forward(X[:4], B)
        each.backward(G[:4], B)
    np.testing.assert_array_equal(layer.dW, fresh.dW)


def test_recurrent_weights_start_orthogonal():
    U = rnn(units=32).W[:, 3:]
    np.testing.assert_allclose(U @ U.T, np.eye(32), atol=1e-5)


@pytest.mark.parametrize("backend", [B, ENGINE])
def test_embedding_looks_up_rows_and_sums_their_gradients(backend):
    layer = Embedding(6, 2)
    layer.build((), np.random.default_rng(0))
    ids = np.array([[1, 5], [1, 0]])
    np.testing.assert_array_equal(layer.forward(ids, backend), layer.W[ids])
    layer.backward(np.arange(8, dtype=np.float32).reshape(2, 2, 2), backend)
    np.testing.assert_array_equal(layer.dW, [[6, 7], [4, 6], [0, 0], [0, 0], [0, 0], [2, 3]])


@pytest.mark.parametrize("bad", [-1, 6])
def test_embedding_refuses_ids_outside_the_vocabulary(bad):
    layer = Embedding(6, 2)
    layer.build((), np.random.default_rng(0))
    with pytest.raises(ValueError, match="token ids"):
        layer.forward(np.array([[0, bad]], np.int32), B)
