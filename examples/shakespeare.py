"""Train on Shakespeare for a few epochs, then let the model write.

    python -m mantissa_rnn.text download
    python examples/shakespeare.py [epochs]
"""
import math
import sys

from mantissa_rnn import LanguageModel, text


def main(epochs):
    corpus = text.tiny_shakespeare()
    vocab = text.CharVocab(corpus)
    tokens = vocab.encode(corpus)
    cut = int(0.9 * len(tokens))

    model = LanguageModel(len(vocab), embed_dim=64, units=256, seed=0)
    print(f"{model.param_count():,} parameters, {len(vocab)} characters")
    model.fit(tokens[:cut], epochs=epochs, verbose=True)

    loss = model.loss(tokens[cut:])
    print(f"held-out text: {loss:.3f} nats, {loss / math.log(2):.2f} bits per character\n")
    print(vocab.decode(model.generate(vocab.encode("ROMEO:"), 400, temperature=0.6)))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
