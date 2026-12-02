"""Figure: reward-drift frontier of toy RL runs (Exp-0b).

Each line follows one estimator through training: x = mean evaluation reward, y = drop in the
base model's log-likelihood of the samples (log scale). Points are medians over seeds at each
evaluation; lower-right is better (more reward, less drift).

Usage: python paper/figures/plot_frontier.py results/toy paper/figures/frontier.pdf
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# (mode, file suffix, label, color, marker); reference palette, adjacent pairs validated (CVD dE >= 9.1);
# markers and direct labels carry identity for the three slots below 3:1 contrast
SERIES = [
    ("shared", "", "ART (shared $G$)", "#2a78d6", "o"),
    ("flash", "", "ART-Flash", "#eb6834", "s"),
    ("tweedie", "", r"Tweedie $J_{\hat\varepsilon}G$", "#1baf7a", "^"),
    ("shrink", "_decomp", "Shrink $\\kappa G$", "#eda100", "D"),
    ("zo_end", "_zoend", "ZO pullback", "#e87ba4", "v"),
    ("oracle", "", "Oracle", "#008300", "P"),
]
PANELS = [("sigmoid", "3e-4", "(a) saturating reward"), ("quadratic", "3e-4", "(b) local reward")]
# direct labels only where line ends are well separated; elsewhere the legend and markers carry identity
LABELED = {"sigmoid": {"shared"}, "quadratic": {"zo_end", "oracle", "shared"}}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def frontier(path, mode):
    runs = [r for r in json.load(open(path))["runs"] if r["mode"] == mode]
    if not runs:
        return [], []
    n = min(len(r["curve"]) for r in runs)
    start = statistics.median(r["curve"][0]["base_logp_median"] for r in runs)
    xs = [statistics.median(r["curve"][i]["reward"] for r in runs) for i in range(n)]
    ys = [max(start - statistics.median(r["curve"][i]["base_logp_median"] for r in runs), 1e-2) for i in range(n)]
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("out")
    args = ap.parse_args()
    root = Path(args.results)
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 1.6, "lines.markersize": 3.2})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    for ax, (reward, lr, title) in zip(axes, PANELS):
        for mode, suffix, label, color, marker in SERIES:
            path = root / f"rl_{reward}_lr{lr}{suffix}.json"
            xs, ys = frontier(path, mode) if path.exists() else ([], [])
            if not xs:
                continue
            ax.plot(xs, ys, color=color, marker=marker, label=label, markeredgecolor="#fcfcfb", markeredgewidth=0.5,
                    markevery=3)
            if mode in LABELED[reward]:
                ax.annotate(label.split(" ")[0], (xs[-1], ys[-1]), xytext=(3, 3 if mode == "zo_end" else 0),
                            textcoords="offset points", fontsize=6.5, color=INK, va="center")
        ax.set_yscale("log")
        ax.set_xlabel("mean reward")
        ax.set_ylabel("log-likelihood drop under base (nats)")
        ax.set_title(title, color=INK, loc="left")
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False, fontsize=7)
    fig.savefig(args.out, dpi=220)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
