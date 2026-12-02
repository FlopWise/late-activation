"""Figure: a stronger training tilt with late activation. NFT at small scale (300 rollouts, one cluster), at beta = 1
(default) and 0.5, each on its full path and with late activation at tau = 0.98, 0.96 and 0.93 on the same checkpoints.
Each curve joins the means over training seeds (bars: standard errors across seeds); faint dots are single seeds.
Left: reward against CLIP diversity; right: reward against drift from the base model (lower is better).
Usage (from the repository root): python paper/figures/plot_recipe.py [CLUSTER] [SEED ...]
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
TAUS = (0.98, 0.96, 0.93)
CURVES = (("NFT, $\\beta = 1$ (default)", "nft", style.NFT), ("NFT, $\\beta = 0.5$", "nft_beta05", style.OURS))
PANELS = (("clip_diversity", "CLIP diversity"), ("drift", "Drift from the base model"))


def load(cluster, tag):
    """A held-out summary; some early runs were evaluated without EMA under the plain tag and with it under -ema."""
    for name in (f"{tag}-ema", tag):
        path = RESULTS / f"{cluster}-{name}.summary.json"
        if path.exists():
            summary = json.loads(path.read_text())
            if tag != "base" and not summary.get("ema"):
                raise SystemExit(f"{path.name} was evaluated without EMA")
            return summary
    return None


def arm(cluster, run, seeds, tau):
    """Per-seed summaries of one run at one schedule (None: the full path), or None unless every seed has one."""
    tags = [f"{run}-s{s}-300" if tau is None else f"gate_{run}-s{s}-300-0_{tau}_1" for s in seeds]
    runs = [load(cluster, t) for t in tags]
    if not all(runs):
        print(f"skipping {run} tau={tau}: missing {[t for t, r in zip(tags, runs) if not r]}")
        return None
    return runs


def main():
    cluster = sys.argv[1] if len(sys.argv) > 1 else "h100"
    seeds = [int(s) for s in sys.argv[2:]] or list(range(42, 52))
    base = load(cluster, "base")["pickscore"]["mean"]
    style.setup(7)
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.75))
    for ax, (key, label) in zip(axes, PANELS):
        for name, run, color in CURVES:
            points = []
            for tau in (None, *TAUS):
                runs = arm(cluster, run, seeds, tau)
                if runs is None:
                    continue
                xs, ys = [r[key]["mean"] for r in runs], [r["pickscore"]["mean"] - base for r in runs]
                ax.plot(xs, ys, linestyle="none", marker="o" if tau is None else "D", markersize=1.6, color=color,
                        alpha=0.3, markeredgewidth=0, zorder=2)
                points.append((tau, statistics.mean(xs), statistics.mean(ys), statistics.stdev(xs) / len(xs) ** 0.5,
                               statistics.stdev(ys) / len(ys) ** 0.5))
            _, mx, my, _, _ = zip(*points)
            ax.plot(mx, my, color=color, linewidth=0.9, zorder=3, label=name)
            for tau, x, y, ex, ey in points:
                ax.errorbar(x, y, xerr=ex, yerr=ey, marker="o" if tau is None else "D", markersize=3.4, color=color,
                            markerfacecolor="white" if tau is None else color, markeredgewidth=0.8,
                            markeredgecolor=color, elinewidth=0.6, capsize=0, linestyle="none", zorder=4)
                if key == "clip_diversity" and run == "nft_beta05" and tau is not None:
                    ax.annotate(f"{tau}", (x, y), xytext=(2, 2.5), textcoords="offset points", fontsize=5.4,
                                color=style.MUTED)
        ax.set_xlabel(label, labelpad=1)
        style.grid(ax)
        tip, tail = ((0.97, 0.98), (0.8, 0.8)) if key == "clip_diversity" else ((0.03, 0.98), (0.2, 0.8))
        ax.annotate("better", xy=tip, xytext=tail, xycoords="axes fraction", ha="center", va="top", fontsize=5.8,
                    color=style.MUTED, arrowprops=dict(arrowstyle="->", color=style.MUTED, linewidth=0.6))
    # the headline comparison: default NFT on its full path against beta = 0.5 with tau = 0.98 (same training compute and
    # network evaluations), joined by an arrow in both panels and quantified in the empty corner of the right one
    default, ours = arm(cluster, "nft", seeds, None), arm(cluster, "nft_beta05", seeds, 0.98)
    mean = lambda runs, key: statistics.mean(r[key]["mean"] for r in runs)  # noqa: E731
    for ax, (key, _) in zip(axes, PANELS):
        start = (mean(default, key), mean(default, "pickscore") - base)
        end = (mean(ours, key), mean(ours, "pickscore") - base)
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=style.INK, linewidth=0.7,
                                                                mutation_scale=6, shrinkA=3, shrinkB=3), zorder=5)
    x, y = mean(default, "clip_diversity"), mean(default, "pickscore") - base
    axes[0].annotate("default NFT", (x, y), xytext=(0, -5), textcoords="offset points", ha="center", va="top",
                     fontsize=5.6, color=style.NFT, fontweight="bold")
    gain = mean(ours, "pickscore") - mean(default, "pickscore")
    clip = mean(ours, "clip_diversity") / mean(default, "clip_diversity") - 1
    drift = mean(ours, "drift") / mean(default, "drift") - 1
    print(f"beta 0.5 + tau 0.98 vs default NFT: reward {gain:+.3f}, CLIP diversity {clip:+.1%}, drift {drift:+.1%}")
    sign = lambda v, fmt: format(v, fmt).replace("-", "\u2212")  # noqa: E731  (a true minus; plain text stays bold)
    axes[1].text(0.97, 0.04, f"$\\beta = 0.5$, $\\tau = 0.98$\nvs default NFT:\nreward {sign(gain, '+.2f')}\n"
                 f"CLIP div. {sign(100 * clip, '+.0f')}%\ndrift {sign(100 * drift, '+.0f')}%", transform=axes[1].transAxes,
                 ha="right", va="bottom", fontsize=5.6, color=style.OURS, fontweight="bold", linespacing=1.15)
    axes[0].set_ylabel("PickScore gain")
    axes[1].tick_params(labelleft=False)
    axes[1].sharey(axes[0])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.02),
               handlelength=1.4, columnspacing=1.0, labelspacing=0.25, fontsize=6)
    markers = [plt.Line2D([], [], marker="o", markersize=3.4, color=style.MUTED, markerfacecolor="white",
                          markeredgewidth=0.8, linestyle="none"),
               plt.Line2D([], [], marker="D", markersize=3.2, color=style.MUTED, linestyle="none")]
    axes[0].legend(markers, ["full path", "late activation"], loc="lower left", frameon=False, fontsize=5.6,
                   handletextpad=0.2, borderaxespad=0.2, labelspacing=0.2)
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0, 1, 0.86))
    out = Path(__file__).with_name("recipe")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=250)


if __name__ == "__main__":
    main()
