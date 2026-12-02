"""Figure: reward against diversity on paper-scale NFT for four ways to trade one for the other, held-out, two seeds.

Late activation, velocity weight and annealed guidance all act on the final adapter at inference; the last two also scale
the LoRA weights instead of the velocity (dashed, one pass); early stopping is the training path itself. Usage (from the repository root): python paper/figures/plot_frontier_nft.py
"""

import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "heldout"
SEEDS = (42, 43)
FULL = "full_nft-s{}-500"
GATES = ("0.7", "0.85", "0.9", "0.93", "0.96", "0.98")
SERIES = (
    ("Late activation (ours, 1 pass)", style.OURS, "o",
     [f"gate_full_nft-s{{}}-500-0_{g}_1" for g in GATES] + [FULL]),
    ("Velocity weight $w$ (2 passes)", style.WEIGHT, "s",
     [f"gate_full_nft-s{{}}-500-0_1_{w}" for w in ("0.25", "0.5", "0.75")] + [FULL]),
    ("AIG on $t$ (2 passes)", style.AIG_T, "^",
     [f"gate_full_nft-s{{}}-500-aig_{p}" for p in ("1", "0.5", "0.25")] + [FULL]),
    ("AIG on step fraction (2 passes)", style.AIG_U, "v",
     [f"gate_full_nft-s{{}}-500-aigu_{p}" for p in ("0.5", "0.25")] + [FULL]),
    ("LoRA scale $s$ (1 pass)", style.WEIGHT, "s--",
     [f"gate_full_nft-s{{}}-500-lora_0_1_{s}" for s in ("0.5", "0.75", "0.9")] + [FULL]),
    ("AIG on step fraction, on LoRA (1 pass)", style.AIG_U, "v--",
     [f"gate_full_nft-s{{}}-500-lora_aigu_{p}" for p in ("0.5", "0.25")] + [FULL]),
    ("Early stopping (rollouts 50–500)", style.EARLY, "D",
     [f"full_nft-s{{}}-{r}" for r in (50, 100, 150, 200, 300, 400, 500)]),
)
# tau labels: (tau, offset in points, alignment), chosen so that no label sits on a line
PANELS = (("clip_diversity", "CLIP diversity", (("0.98", (4, 1), "left"), ("0.96", (3, 2), "left"), ("0.93", (3, 2), "left"), ("0.85", (3, 2), "left"),
                                                ("0.7", (0, 4), "center"))),
          ("diversity", "Latent diversity", (("0.98", (4, 0), "left"), ("0.96", (4, 0), "left"), ("0.93", (4, 0), "left"),
                                             ("0.85", (4, 0), "left"), ("0.7", (0, 4), "center"))))


def point(tag, key, base):
    runs = [json.loads((RESULTS / f"h100-{tag.format(s)}.summary.json").read_text()) for s in SEEDS
            if (RESULTS / f"h100-{tag.format(s)}.summary.json").exists()]
    if len(runs) < len(SEEDS):
        return None
    return statistics.mean(r["pickscore"]["mean"] for r in runs) - base, statistics.mean(r[key]["mean"] for r in runs)


def main():
    base = json.loads((RESULTS / "h100-base.summary.json").read_text())["pickscore"]["mean"]
    style.setup(7)
    fig, axes = plt.subplots(1, 2, figsize=(6.875, 2.05))
    for ax, (key, label, marked) in zip(axes, PANELS):
        for i, (name, color, marker, tags) in enumerate(SERIES):
            path = [p for p in (point(t, key, base) for t in tags) if p]
            xs, ys = zip(*path)
            ours, scaled = i == 0, marker.endswith("--")
            ax.plot(xs, ys, color=color, marker=marker[0], markersize=3.6 if ours else 3.0, linewidth=1.8 if ours else 1.0,
                    linestyle="--" if scaled else "-", label=name, zorder=5 if ours else 3,
                    markerfacecolor="white" if scaled else color, markeredgecolor=color if scaled else "white",
                    markeredgewidth=0.7 if scaled else 0.4)
        for g, offset, align in marked:  # threshold of each late-activation point
            x, y = point(f"gate_full_nft-s{{}}-500-0_{g}_1", key, base)
            ax.annotate(g, (x, y), xytext=offset, textcoords="offset points", ha=align, va="bottom" if offset[1] else
                        "center", fontsize=5.6, color=style.OURS)
        x, y = point(FULL, key, base)
        ax.plot([x], [y], marker="*", markersize=7, color=style.NFT, markeredgecolor="white", markeredgewidth=0.4,
                zorder=6, linestyle="none", label="NFT, full path")
        ax.annotate("better", xy=(0.97, 0.97), xytext=(0.84, 0.84), xycoords="axes fraction", ha="right", va="top",
                    fontsize=6, color=style.MUTED,
                    arrowprops=dict(arrowstyle="->", color=style.MUTED, linewidth=0.7, shrinkA=0, shrinkB=0))
        ax.set_xlabel("Held-out PickScore gain")
        ax.set_ylabel(label)
        style.grid(ax)
        ax.set_xlim(1.5, 3.85)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.4,
               handlelength=1.8, labelspacing=0.35, fontsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=1.5, rect=(0, 0, 1, 0.85))
    out = Path(__file__).with_name("frontier_nft")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
