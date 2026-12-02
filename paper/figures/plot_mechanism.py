"""Figure: the reward signal enters NFT through the high-noise states (training diagnostics at 50 rollouts, small scale).

Each row is one training variant. The bar on the left shows, along t from 1 (noise) to 0, where the loss applies the
reward tilt, where it trains without it, and where it does not train at all; the dot on the right is the 10-step
evaluation reward with the adapter as trained (results/training_diagnostics.json, mean over the seeds it has).
Usage (from the repository root): python paper/figures/plot_mechanism.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TILT, PLAIN, NONE = "#3a3a3a", "#cfcfcf", "white"
# (label, runs, color, segments as (t_high, t_low, kind) from noise to data)
ROWS = (("NFT", ("nft-s42", "nft-s43"), style.NFT, ((1, 0, TILT),)),
        ("Tilt at $t > 0.85$ only", ("nft_highonly-s42",), style.NFT, ((1, 0.85, TILT), (0.85, 0, PLAIN))),
        ("Tilt at $t \\leq 0.85$ only", ("nft_lowonly-s42",), style.NFT, ((1, 0.85, PLAIN), (0.85, 0, TILT))),
        ("Train $t \\leq 0.85$ only", ("nft_i0_85-s42", "nft_i0_85-s43"), style.NFT, ((1, 0.85, NONE), (0.85, 0, TILT))))


def main():
    d = json.loads((ROOT / "results" / "training_diagnostics.json").read_text())
    style.setup(7)
    fig = plt.figure(figsize=(3.3, 1.22))
    glyph = fig.add_axes((0.36, 0.29, 0.17, 0.53))
    dots = fig.add_axes((0.56, 0.29, 0.42, 0.53), sharey=glyph)
    n = len(ROWS)
    for i, (label, runs, color, segments) in enumerate(ROWS):
        y = n - 1 - i
        for high, low, kind in segments:
            glyph.add_patch(Rectangle((1 - high, y - 0.3), high - low, 0.6, facecolor=kind, edgecolor=style.MUTED,
                                      linewidth=0.5))
        value = sum(d["runs"][r] for r in runs) / len(runs)
        dots.plot([value], [y], marker="o", markersize=4, color=color, markeredgecolor="white", markeredgewidth=0.4,
                  zorder=3, linestyle="none")
        dots.text(value + 0.0055, y, f"{value:.2f}", va="center", ha="left", fontsize=5.8, color=style.INK)
        glyph.text(-0.08, y, label, ha="right", va="center", fontsize=6.2, clip_on=False)
    glyph.set_xlim(0, 1)
    glyph.set_ylim(-0.6, n - 0.4)
    glyph.set_xticks([0, 0.15, 1])
    glyph.set_xticklabels(["1", "", "0"])
    glyph.text(0.15, n - 0.45, "0.85", ha="center", va="bottom", fontsize=5.6, color=style.MUTED)
    glyph.set_xlabel("Noise level $t$", labelpad=1)
    glyph.tick_params(axis="y", left=False, labelleft=False)
    glyph.spines["left"].set_visible(False)
    dots.axvline(d["base"], color=style.BASE, linewidth=0.8, linestyle="--", zorder=1)
    dots.text(d["base"] - 0.003, n - 0.55, "base", ha="right", va="center", fontsize=5.8, color=style.MUTED)
    dots.set_xlim(0.71, 0.895)
    dots.set_xticks([0.75, 0.80, 0.85])
    dots.set_xlabel("Normalized reward at 50 rollouts", labelpad=1)
    dots.tick_params(axis="y", left=False, labelleft=False)
    dots.spines["left"].set_visible(False)
    style.grid(dots)
    dots.grid(axis="y", visible=False)
    fig.legend([Patch(facecolor=k, edgecolor=style.MUTED, linewidth=0.5) for k in (TILT, PLAIN, NONE)],
               ["reward tilt", "trained, no tilt", "not trained"], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.6, 1.03), handlelength=1.2, columnspacing=1.0, fontsize=6)
    out = Path(__file__).with_name("mechanism")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=250)


if __name__ == "__main__":
    main()
