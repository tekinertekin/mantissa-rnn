# Changelog

Release notes for **mantissa-rnn**, newest first.

---

## v0.2.0 (January 1, 2027)

- One epoch of the benchmark takes 0.7 s instead of 0.9 on an M4 and peaks at 48 MiB
  instead of 55, with the same loss: the samples of a batch are shared among threads, and
  the engine sums the weight gradients on the way back instead of keeping their operands.
- `RNN.backward` no longer overwrites the states.
- Needs mantissa-core 0.3.0 and mantissa-nn 0.3.0; 0.1.0 does not work with that engine.

## v0.1.0 (December 30, 2026)

First version: `RNN` and `Embedding` layers, `LanguageModel` with truncated
backpropagation through time and gradient clipping, a character vocabulary, and a
benchmark against PyTorch. Needs mantissa-core 0.2.12 and mantissa-nn 0.2.0.
