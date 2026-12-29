import numpy as np
import pytest

from mantissa_rnn import LanguageModel
from mantissa_rnn.text import CharVocab

ABC = np.tile(np.arange(5), 200)


def small(**kw):
    return LanguageModel(5, embed_dim=8, units=16, **kw)


def test_learns_a_cycle_and_continues_it():
    model = small().fit(ABC, epochs=20, batch_size=4, seq_len=10, lr=0.01)
    assert model.history_["loss"][-1] < 0.05 < model.history_["loss"][0]
    np.testing.assert_array_equal(model.generate([3, 4], 7, temperature=0), [0, 1, 2, 3, 4, 0, 1])


def test_remembers_beyond_one_step():
    """0 0 1 1 0 0 1 1: the next token needs the last two, not one."""
    tokens = np.tile([0, 0, 1, 1], 200)
    model = small().fit(tokens, epochs=20, batch_size=4, seq_len=8, lr=0.01)
    assert model.loss(tokens, batch_size=1) < 0.05


def test_backends_agree():
    a, b = (small(layers=2, backend=name).fit(ABC, batch_size=4, seq_len=7)
            for name in ("mantissa", "numpy"))
    assert a.history_["loss"][0] == pytest.approx(b.history_["loss"][0], abs=1e-4)
    np.testing.assert_allclose(a.layers[1].W, b.layers[1].W, atol=1e-4)


def test_same_seed_same_model():
    a, b = (small(seed=3).fit(ABC, batch_size=4) for _ in range(2))
    np.testing.assert_array_equal(a.layers[1].W, b.layers[1].W)
    np.testing.assert_array_equal(a.generate([0], 20, seed=1), b.generate([0], 20, seed=1))


def test_the_gradient_norm_is_clipped():
    model = small()
    for layer in model.layers:
        for name in layer.params:
            getattr(layer, "d" + name)[...] = 1.0
    model._clip_gradients(0.5)
    square = sum((getattr(l, "d" + n) ** 2).sum() for l in model.layers for n in l.params)
    assert np.sqrt(square) == pytest.approx(0.5, rel=1e-5)


def test_a_long_prompt_is_read_in_pieces():
    """Same continuation as one step at a time, whatever the length."""
    model = LanguageModel(5, 8, 16, seed=3)
    prompt = np.random.default_rng(0).integers(0, 5, 150)
    model.reset_state()
    for token in prompt:
        logits = model._forward(np.array([[token]], np.int32), train=False)
    assert model.generate(prompt, 1, temperature=0)[0] == logits[-1].argmax()


def test_loss_leaves_the_model_alone():
    model = small().fit(ABC, batch_size=4)
    W = model.layers[1].W.copy()
    assert model.loss(ABC) == model.loss(ABC)
    np.testing.assert_array_equal(model.layers[1].W, W)


def test_the_ramp_ends_with_the_last_step(monkeypatch):
    """Too short a plan raises, too long a one stops above zero. The batches here do
    not come out even."""
    seen = []
    monkeypatch.setattr("mantissa_nn.optim.ramp", lambda t, n: seen.append((t, n)) or 1.0)
    small().fit(ABC, epochs=2, batch_size=4, seq_len=100)   # 249 steps
    assert seen == [(t, 6) for t in range(1, 6 + 1)]


def test_divergence_is_an_error():
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="diverged"):
        small().fit(ABC, epochs=5, lr=1e30, clip=0, optimizer="sgd")


@pytest.mark.parametrize("tokens, message", [
    ([0, 5], "lie in"), ([-1, 2], "lie in"), ([0.5, 1.0], "integers"),
    ([[0, 1]], "flat"), ([0, 1], "cannot fill")])
def test_bad_tokens_are_refused(tokens, message):
    with pytest.raises(ValueError, match=message):
        small().fit(tokens)


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match="backend"):
        small(backend="cuda")
    with pytest.raises(ValueError, match="layers"):
        small(layers=0)
    with pytest.raises(ValueError, match="prompt"):
        small().generate([], 3)


def test_vocab_round_trip():
    vocab = CharVocab("hello world")
    assert vocab.decode(vocab.encode("low")) == "low"
    assert len(vocab) == 8
    with pytest.raises(ValueError, match="'z'"):
        vocab.encode("z")
