"""Figure: diversity per prompt, 16 seeds for each of 64 held-out prompts (paper-scale NFT after 500 rollouts).

Left: DINO Vendi of every prompt, sorted by the base model's, for the base model, NFT and late activation at
tau = 0.96 and 0.85 (mean of training seeds 42 and 43). Right: the same prompts paired, late activation at tau = 0.96
against velocity weight 0.75 and AIG on the step fraction at p = 0.25, which keep about the same share of the gain.
Usage (from the repository root): python paper/figures/plot_perprompt.py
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
RESULTS = ROOT / "results" / "s16"
SEEDS = (42, 43)
KEY = "dino_vendi"
LINES = (("full_nft-s{}-500", "NFT", style.NFT, "o"),
         ("gate_full_nft-s{}-500-0_0.96_1", "$\\tau$ = 0.96", style.OURS, "D"),
         ("gate_full_nft-s{}-500-0_0.85_1", "$\\tau$ = 0.85", style.OURS_LIGHT, "D"))
PAIRS = (("gate_full_nft-s{}-500-0_1_0.75", "weight 0.75", style.WEIGHT, "s"),
         ("gate_full_nft-s{}-500-aigu_0.25", "AIG-u 0.25", style.AIG_U, "^"))
MARKED = "Two adorable cats"  # the teaser's first prompt


def records(tag):
    return {r["prompt_index"]: r for r in json.loads((RESULTS / f"s16_{tag}.json").read_text())["records"]}


def mean_over_seeds(tag):
    runs = [records(tag.format(s)) for s in SEEDS]
    return {p: statistics.mean(run[p][KEY] for run in runs) for p in runs[0]}


def main():
    base = records("base")
    order = sorted(base, key=lambda p: base[p][KEY])
    style.setup(7)
    fig = plt.figure(figsize=(3.3, 1.7))
    left = fig.add_axes((0.12, 0.19, 0.52, 0.66))
    right = fig.add_axes((0.75, 0.19, 0.23, 0.66))
    xs = range(len(order))
    nft = mean_over_seeds(LINES[0][0])
    for x, p in zip(xs, order):  # the drop from the base model, per prompt
        left.plot([x, x], [nft[p], base[p][KEY]], color=style.GRID, linewidth=0.6, zorder=1)
    left.plot(xs, [base[p][KEY] for p in order], linestyle="none", marker="o", markersize=2.2, color=style.BASE,
              markeredgewidth=0, label="Base", zorder=2)
    for tag, name, color, marker in LINES:
        values = mean_over_seeds(tag)
        left.plot(xs, [values[p] for p in order], linestyle="none", marker=marker, markersize=2.2, color=color,
                  markeredgewidth=0, label=name, zorder=3)
    marked = next(x for x, p in zip(xs, order) if base[p]["prompt"].startswith(MARKED))
    left.annotate("cats (Fig. 1)", xy=(marked, nft[order[marked]]), xytext=(marked + 5, 0.95), fontsize=5.6,
                  color=style.MUTED, ha="left", va="center",
                  arrowprops=dict(arrowstyle="-", color=style.MUTED, linewidth=0.5))
    left.set_xlim(-1, len(order))
    left.set_ylim(0.5, max(base[p][KEY] for p in order) + 0.6)
    left.set_xticks([])
    left.set_xlabel("64 prompts, by the base model's diversity", labelpad=2)
    left.set_ylabel("DINO Vendi (of 16)")
    style.grid(left)
    left.grid(axis="x", visible=False)
    left.legend(loc="lower left", bbox_to_anchor=(-0.03, 0.98), ncol=4, frameon=False, handletextpad=0.05,
                columnspacing=0.6, borderaxespad=0.1, markerscale=1.5, fontsize=6)
    ours = mean_over_seeds(LINES[1][0])
    hi = 0
    for tag, name, color, marker in PAIRS:
        other = mean_over_seeds(tag)
        right.plot([other[p] for p in order], [ours[p] for p in order], linestyle="none", marker=marker,
                   markersize=2.2, color=color, markeredgewidth=0, label=name, zorder=3)
        hi = max(hi, *other.values(), *ours.values())
        print(name, "tau 0.96 above on", sum(ours[p] > other[p] for p in order), "of", len(order))
    right.plot([1, hi + 0.3], [1, hi + 0.3], color=style.MUTED, linewidth=0.6, linestyle=(0, (3, 2)), zorder=1)
    right.set_xlim(1, hi + 0.3)
    right.set_ylim(1, hi + 0.3)
    right.set_xlabel("Other schedule", labelpad=2)
    right.set_ylabel("$\\tau$ = 0.96", labelpad=1)
    style.grid(right)
    right.legend(loc="upper left", frameon=False, handletextpad=0.05, borderaxespad=0.2, labelspacing=0.15,
                 markerscale=1.5, fontsize=5.6, handlelength=1.0)
    out = Path(__file__).with_name("perprompt")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=250)


if __name__ == "__main__":
    main()
