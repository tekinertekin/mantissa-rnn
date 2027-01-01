# mantissa-rnn

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)
[![Engine](https://img.shields.io/badge/engine-mantissa-00599C.svg)](https://github.com/tekinertekin/mantissa)

**A simple recurrent network and a character-level language model on the
[mantissa](https://github.com/tekinertekin/mantissa) C engine.**

The other packages of the family look at an image or a table row all at once. This
one reads a sequence one step at a time and keeps a memory of what it has read:

```
h[t] = tanh(W @ [x[t], h[t-1]] + b)
```

That is the simple recurrent network of Elman (1990), trained by backpropagation
through time, and nothing more: no gates, no attention. After eight passes over
Shakespeare, 103,041 parameters write this:

> GREGORY:<br>
> Who should person;<br>
> And a man my will to stressire you are by the<br>
> yeaving many the day, by thee:<br>
> The stood the counsel,

It has learned to spell, to break lines and to announce speakers. It has not
learned to mean anything.

## Install

```sh
pip install mantissa-rnn
```

This pulls [mantissa-core](https://github.com/tekinertekin/mantissa), the C engine, as a
prebuilt wheel. The benchmark also needs PyTorch and a checkout of this repository.

## Quickstart

```sh
python -m mantissa_rnn.text download      # 1.1 MB; nothing downloads by itself
```

```python
from mantissa_rnn import LanguageModel, text

corpus = text.tiny_shakespeare()
vocab = text.CharVocab(corpus)            # 65 characters <-> ids
tokens = vocab.encode(corpus)

model = LanguageModel(len(vocab), embed_dim=64, units=256)
model.fit(tokens[:1_000_000], epochs=8, verbose=True)

print(model.loss(tokens[1_000_000:]))     # nats per character on unseen text
print(vocab.decode(model.generate(vocab.encode("ROMEO:"), 400, temperature=0.6)))
```

Any sequence of small integers will do in place of characters.

| method | does |
|---|---|
| `fit(tokens, epochs, batch_size, seq_len, lr, clip, optimizer, momentum, ramp)` | trains on one long sequence; Adam by default; the learning rate rises at first and falls to zero at the end; `history_["loss"]` per epoch |
| `loss(tokens)` | mean loss in nats per token |
| `generate(prompt, length, temperature, seed)` | continues a prompt; temperature 0 always takes the likeliest token |

`RNN` and `Embedding` are ordinary mantissa-nn layers over `(steps, batch, features)`
arrays and can be used on their own.

## How it works

- **A step is one dense layer.** The input and the previous state lie side by side,
  so a step costs what a batched dense pass costs. The engine loops over the steps
  itself and rearranges the weights for the matrix unit once per sequence.
- **Backward** walks the steps in reverse to get the gradient of every state, which
  has to happen in order. The weight gradient is a sum over steps and samples alike,
  so it is one pass over all of them at the end.
- **Truncated backpropagation.** The text is cut into parallel streams and read 64
  characters at a time. The state is carried from one piece to the next, the
  gradient is not (Williams & Peng, 1990; Mikolov et al., 2010).
- **Two guards against exploding gradients**: the recurrent weights start as a
  random orthogonal matrix, which neither grows nor shrinks a state (Saxe et al.,
  2014), and the norm of the gradient is clipped (Pascanu et al., 2013).

What it cannot do well is remember for long: the gradient fades over the steps
(Bengio, Simard & Frasconi, 1994). Gated cells are the known answer and are not in
this package.

## Results

One epoch over 1,003,854 characters, one layer of 256 units, Adam, the same initial
weights and batches for everyone. Apple M4, CPU only, medians of five runs in random
order; the loss is on the last tenth of the text, mean and standard deviation over
five seeds (`python -m bench.speed`).

| engine | one epoch | peak memory | test loss (nats/char) |
|---|--:|--:|--:|
| mantissa | **0.7 s** | **48 MiB** | 1.728 ± 0.006 |
| this package's numpy backend | 1.8 s | 52 MiB | 1.728 ± 0.006 |
| PyTorch 2.8 | 2.5 s | 292 MiB | 1.728 ± 0.006 |

![One epoch, peak memory and test loss of the three engines](https://raw.githubusercontent.com/tekinertekin/mantissa-rnn/main/assets/benchmark.png)

- **All three learn the same model**, to the third decimal.
- **The C engine is fastest**, 3.6× ahead of PyTorch and 2.6× of numpy. On an M4 it
  runs the matrix products on the matrix unit, as numpy does through Apple's
  Accelerate, and shares the samples of a batch among four threads. On a machine without
  the unit the order may well be another.
- **Memory** is a sixth of PyTorch's, most of which is the framework itself.
- Eight epochs reach 1.598 nats, 2.31 bits per character
  (`python examples/shakespeare.py`).

## References

- Elman (1990), "Finding Structure in Time", *Cognitive Science* 14(2)
- Werbos (1990), "Backpropagation Through Time: What It Does and How to Do It",
  *Proceedings of the IEEE* 78(10)
- Williams & Peng (1990), "An Efficient Gradient-Based Algorithm for On-Line Training
  of Recurrent Network Trajectories", *Neural Computation* 2(4)
- Bengio, Simard & Frasconi (1994), "Learning Long-Term Dependencies with Gradient
  Descent is Difficult", *IEEE Transactions on Neural Networks* 5(2)
- Mikolov et al. (2010), "Recurrent Neural Network Based Language Model", Interspeech
- Pascanu, Mikolov & Bengio (2013), "On the Difficulty of Training Recurrent Neural
  Networks", ICML ([arXiv:1211.5063](https://arxiv.org/abs/1211.5063))
- Saxe, McClelland & Ganguli (2014), "Exact Solutions to the Nonlinear Dynamics of
  Learning in Deep Linear Neural Networks", ICLR
  ([arXiv:1312.6120](https://arxiv.org/abs/1312.6120))

The text is the "Tiny Shakespeare" file of Karpathy's
[char-rnn](https://github.com/karpathy/char-rnn).

## The mantissa family

Part of the **mantissa** family: a low-precision engine written in C, with small
Python packages built on top. ⭐ marks where you are.

- [mantissa](https://github.com/tekinertekin/mantissa) — low-precision neural-network engine in C (the core)
  - [mantissa-perceptron](https://github.com/tekinertekin/mantissa-perceptron) — perceptron & ADALINE, the linear classics
  - [mantissa-nn](https://github.com/tekinertekin/mantissa-nn) — shared neural-net primitives (layers, engine binding)
    - [mantissa-cnn](https://github.com/tekinertekin/mantissa-cnn) — convolutional networks for images
      - [mantissa-auto-encoder](https://github.com/tekinertekin/mantissa-auto-encoder) — autoencoders for denoising & super-resolution
      - [mantissa-interpret](https://github.com/tekinertekin/mantissa-interpret) — CNN interpretability (occlusion, saliency, Grad-CAM)
      - [mantissa-embed](https://github.com/tekinertekin/mantissa-embed) — CNN metric learning (image embeddings for similarity & retrieval)
    - [mantissa-mlp](https://github.com/tekinertekin/mantissa-mlp) — multilayer perceptrons, fully-connected nets
    - ⭐ **mantissa-rnn** — a simple recurrent network for sequences *(you are here)*
      - [mantissa-gru](https://github.com/tekinertekin/mantissa-gru) — a gated recurrent unit

## License

MIT — © Tekin Ertekin.
