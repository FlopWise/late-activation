"""Figure: reward-diversity paths at paper scale (64 prompts x 18 samples), held-out, two seeds.

Each line follows one method through rollouts 200-500: x = held-out PickScore gain over the base model, y = diversity
in latent space (left) and CLIP space (right). Base model: 1.073 and 0.278, off the axes.

Usage (from the repository root): python3 paper/figures/plot_paper_scale.py
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "heldout"
# same categorical order and hues as plot_frontier.py, ART keeps its colour; identity also carried by markers and labels
SERIES = (("full_nft", "DiffusionNFT", "#eb6834", "s"), ("full_art_rn", "Renoised ART", "#1baf7a", "^"),
          ("full_art", "ART", "#2a78d6", "o"))
PANELS = (("diversity", "Latent diversity"), ("clip_diversity", "CLIP diversity"))
ROLLOUTS, SEEDS = (200, 300, 400, 500), (42, 43)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def point(method, rollouts, key, base):
    runs = [RESULTS / f"h100-{method}-s{seed}-{rollouts}.summary.json" for seed in SEEDS]
    runs = [json.loads(p.read_text()) for p in runs if p.exists()]
    if len(runs) < len(SEEDS):
        return None
    return statistics.mean(r["pickscore"]["mean"] for r in runs) - base, statistics.mean(r[key]["mean"] for r in runs)


def main():
    base = json.loads((RESULTS / "h100-base.summary.json").read_text())["pickscore"]["mean"]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.25))
    for ax, (key, label) in zip(axes, PANELS):
        for method, name, color, marker in SERIES:
            path = [p for p in (point(method, r, key, base) for r in ROLLOUTS) if p]
            if not path:
                continue
            xs, ys = zip(*path)
            ax.plot(xs, ys, color=color, marker=marker, markersize=4.5, linewidth=1.5, label=name, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.6)
            ax.annotate(name, (xs[-1], ys[-1]), xytext=(4, 5), textcoords="offset points", color=INK, fontsize=7)
        ax.set_xlabel(r"Held-out PickScore gain")
        ax.set_ylabel(label)
        ax.grid(color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(length=2)
        ax.margins(x=0.16, y=0.14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = Path(__file__).with_name("paper_scale")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
