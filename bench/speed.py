"""One epoch of Tiny Shakespeare, the same model in three engines.

    python -m bench.speed [--repeats 5]

Every contender starts from the same weights, reads the same batches in the same
order and clips and steps the same way, so the losses should agree and the time
is the only thing left to compare. Each run is a process of its own, in random
order; the peak memory is the process's, interpreter and data included. The samples go
to bench/results/speed.json, which bench.plots draws.
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

CONTENDERS = ("mantissa", "numpy", "torch")
EMBED, UNITS, BATCH, SEQ, LR, CLIP = 64, 256, 32, 64, 0.008, 1.0


def cpu():
    import platform
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                       text=True).strip()
    return platform.processor() or platform.machine()


def corpus():
    from mantissa_rnn import text
    raw = text.tiny_shakespeare()
    vocab = text.CharVocab(raw)
    tokens = vocab.encode(raw)
    cut = int(0.9 * len(tokens))
    return len(vocab), tokens[:cut], tokens[cut:]


def run_ours(backend, seed):
    from mantissa_rnn import LanguageModel
    vocab, train, test = corpus()
    model = LanguageModel(vocab, EMBED, UNITS, seed=seed, backend=backend)
    start = time.perf_counter()
    model.fit(train, 1, BATCH, SEQ, LR, CLIP)
    seconds = time.perf_counter() - start
    return seconds, model.history_["loss"][0], model.loss(test)


def run_torch(seed):
    import torch
    import torch.nn.functional as F
    from mantissa_nn.optim import ramp
    from mantissa_rnn import LanguageModel
    vocab, train, test = corpus()
    ours = LanguageModel(vocab, EMBED, UNITS, seed=seed, backend="numpy")
    X, Y = (torch.from_numpy(a).long() for a in ours._streams(train, BATCH))
    Xt, Yt = (torch.from_numpy(a).long() for a in ours._streams(test, BATCH))

    embed, rnn, head = (torch.nn.Embedding(vocab, EMBED), torch.nn.RNN(EMBED, UNITS),
                        torch.nn.Linear(UNITS, vocab))
    e, r, d = ours.layers
    with torch.no_grad():
        embed.weight.copy_(torch.from_numpy(e.W))
        rnn.weight_ih_l0.copy_(torch.from_numpy(r.W[:, :EMBED]))
        rnn.weight_hh_l0.copy_(torch.from_numpy(r.W[:, EMBED:]))
        head.weight.copy_(torch.from_numpy(d.W))
        for bias in (rnn.bias_ih_l0, rnn.bias_hh_l0, head.bias):
            bias.zero_()
    rnn.bias_hh_l0.requires_grad_(False)                 # a second bias adds nothing
    params = [p for m in (embed, rnn, head) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=LR)
    steps = -(-len(X) // SEQ)                            # the same ramp as fit()
    ramped = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: ramp(min(t + 1, steps), steps))

    def epoch(X, Y, train):
        state, total = None, 0.0
        for s in range(0, len(X), SEQ):
            h, state = rnn(embed(X[s:s + SEQ]), state)
            loss = F.cross_entropy(head(h).flatten(0, 1), Y[s:s + SEQ].flatten())
            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, CLIP)
                opt.step()
                ramped.step()
            state = state.detach()
            total += loss.item() * Y[s:s + SEQ].numel()
        return total / X.numel()

    start = time.perf_counter()
    train_loss = epoch(X, Y, True)
    seconds = time.perf_counter() - start
    with torch.no_grad():
        return seconds, train_loss, epoch(Xt, Yt, False)


def child(name, seed):
    seconds, train, test = run_torch(seed) if name == "torch" else run_ours(name, seed)
    print(json.dumps(dict(seconds=seconds, train=train, test=test)))


def measure(name, seed):
    p = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "bench.speed", "--child", name,
                          "--seed", str(seed)], stdout=subprocess.PIPE, text=True)
    out = p.stdout.read()
    _, status, usage = os.wait4(p.pid, 0)
    if status:
        raise SystemExit(f"{name} failed")
    unit = 1 if sys.platform == "darwin" else 1024       # ru_maxrss: bytes or KiB
    return dict(json.loads(out), rss=usage.ru_maxrss * unit / 2**20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--child", choices=CONTENDERS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.repeats < 2:
        ap.error("--repeats must be at least 2")
    if args.child:
        return child(args.child, args.seed)

    runs = {name: [] for name in CONTENDERS}
    for seed in range(args.repeats):
        for name in random.sample(CONTENDERS, len(CONTENDERS)):
            runs[name].append(measure(name, seed))
    print("| engine | one epoch | peak memory | test loss (nats/char) |\n|---|--:|--:|--:|")
    for name, rows in runs.items():
        mid = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        spread = statistics.stdev(r["test"] for r in rows)
        mean = statistics.mean(r["test"] for r in rows)
        print(f"| {name} | {mid['seconds']:.1f} s | {mid['rss']:.0f} MiB "
              f"| {mean:.3f} ± {spread:.3f} |")
    import datetime                                      # not in the measured processes
    import platform
    from importlib.metadata import version
    out = Path(__file__).parent / "results" / "speed.json"
    out.parent.mkdir(exist_ok=True)
    env = dict(cpu=cpu(), python=platform.python_version(), mantissa=version("mantissa-core"),
               torch=version("torch"), date=str(datetime.date.today()))
    out.write_text(json.dumps(dict(model=f"RNN with {UNITS} units", env=env, runs=runs), indent=2))


if __name__ == "__main__":
    main()
