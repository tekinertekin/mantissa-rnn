"""Draws assets/benchmark.png from bench/results/speed.json.

    python -m bench.speed && python -m bench.plots
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench" / "results" / "speed.json"
# the colours and the surface of the family's other benchmark charts
COLORS = {"mantissa": "#2a78d6", "numpy": "#1baf7a", "torch": "#e34948"}
LABELS = {"mantissa": "ours\n(mantissa)", "numpy": "vanilla\nnumpy", "torch": "torch"}
SURFACE, INK, INK2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def main():
    if not RESULTS.is_file():
        raise SystemExit("bench/results/speed.json missing: run python -m bench.speed first")
    data = json.loads(RESULTS.read_text())
    env, runs = data["env"], data["runs"]
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": AXIS,
        "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "grid.color": GRID,
        "font.size": 10})
    panels = (("seconds", "One epoch (s)", "{:.2f}", statistics.median),
              ("rss", "Peak memory (MiB)", "{:.0f}", statistics.median),
              ("test", "Test loss (nats/char)", "{:.3f}", statistics.mean))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    for ax, (key, title, fmt, middle) in zip(axes, panels):
        for i, (name, rows) in enumerate(runs.items()):
            values = [r[key] for r in rows]
            height = middle(values)
            error = statistics.stdev(values) if key == "test" else None
            ax.bar(i, height, 0.62, color=COLORS[name], yerr=error, ecolor=INK2, capsize=4)
            ax.annotate(fmt.format(height), (i, height + (error or 0)), (0, 4),
                        textcoords="offset points", ha="center", color=INK2)
        ax.set_xticks(range(len(runs)), [LABELS[n] for n in runs])
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.margins(y=0.12)
    n = len(next(iter(runs.values())))
    fig.suptitle(f"{data['model']}, Tiny Shakespeare, lower is better", x=0.012, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.012, 0.885, f"{env['cpu']}  ·  mantissa {env['mantissa']}  ·  torch "
             f"{env['torch']}  ·  {n} runs in random order  ·  {env['date']}",
             color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = ROOT / "assets" / "benchmark.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, metadata={"Software": None})
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
