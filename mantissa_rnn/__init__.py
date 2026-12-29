"""mantissa-rnn: a simple recurrent network and a character-level language model
on the mantissa C engine.

>>> from mantissa_rnn import LanguageModel, text
>>> corpus = text.tiny_shakespeare()
>>> vocab = text.CharVocab(corpus)
>>> model = LanguageModel(len(vocab)).fit(vocab.encode(corpus))
>>> print(vocab.decode(model.generate(vocab.encode("ROMEO:"), 200)))
"""
from .layers import RNN, Embedding
from .model import LanguageModel

__version__ = "0.1.0"
__all__ = ["RNN", "Embedding", "LanguageModel"]
