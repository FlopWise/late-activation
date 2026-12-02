"""Figure: exact statewise tilt vs estimators on analytic Gaussian mixtures (Exp-0a).

Three panels over the noise level t (pure noise on the left): (a) share of the prompt-level
covariance that is inter-state, (b) cosine of each estimator with the exact statewise tilt,
(c) estimator-to-exact magnitude ratio (log scale).

Usage: python paper/figures/plot_exp0a.py results/toy/diagnostics_d64.json paper/figures/exp0a.pdf [--reward sigmoid]
"""

import argparse
import json
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference categorical palette (validated: adjacent CVD dE >= 9.1, normal-vision >= 19.6); every
# series also carries a marker and a direct label because three slots sit below 3:1 contrast
SERIES = [
    ("art_K", "ART (shared $G$)", "#2a78d6", "o"),
    ("tweedie_transport", r"Tweedie $J_{\hat\varepsilon}G$", "#eb6834", "s"),
    ("wiener_diag", "Wiener (diagonal)", "#1baf7a", "^"),
    ("tweedie_ls", r"Pullback $\Sigma_{0|t}\hat a$", "#eda100", "D"),
    ("kde_h1", "Group KDE", "#e87ba4", "v"),
]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--reward", default="sigmoid")
    args = ap.parse_args()
    d = json.load(open(args.data))
    cos, mag, share = defaultdict(dict), defaultdict(dict), {}
    for r in d["rows"]:
        if r["reward"] != args.reward:
            continue
        if r["estimator"] == "_H1_inter_share":
            share[r["t"]] = r["cos_mean"]
        cos[r["estimator"]][r["t"]] = r["cos_mean"]
        if "mag_ratio_geomean" in r:
            mag[r["estimator"]][r["t"]] = r["mag_ratio_geomean"]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 2, "lines.markersize": 4.5})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), constrained_layout=True)
    ts = sorted(share, reverse=True)
    ax = axes[0]
    ax.plot(ts, [share[t] for t in ts], color=INK, marker="o")
    ax.set_ylabel("inter-state share")
    ax.set_ylim(0, 1.02)
    ax.set_title("(a) Lemma 1 split", color=INK, loc="left")
    for key, label, color, marker in SERIES:
        for ax, table in ((axes[1], cos), (axes[2], mag)):
            pts = sorted(table[key].items(), reverse=True)
            if not pts:
                continue
            ax.plot([t for t, _ in pts], [v for _, v in pts], color=color, marker=marker, label=label,
                    markeredgecolor="#fcfcfb", markeredgewidth=0.8)
    axes[1].set_ylabel("cosine with exact tilt")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("(b) direction", color=INK, loc="left")
    axes[2].set_yscale("log")
    axes[2].axhline(1.0, color=MUTED, linewidth=0.8, linestyle=":")
    axes[2].set_ylabel("magnitude ratio (est / exact)")
    axes[2].set_title("(c) magnitude", color=INK, loc="left")
    for ax in axes:
        ax.set_xlim(1.03, 0.0)  # pure noise on the left, as in sampling
        ax.set_xlabel("noise level $t$")
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    # direct labels at the low-noise end of the magnitude panel; legend carries the full names
    nudge = {"kde_h1": 4, "wiener_diag": -4}  # points; keeps the two close labels apart
    for key, label, color, _ in SERIES:
        pts = sorted(mag[key].items())
        if pts:
            axes[2].annotate(label.split(" ")[0], (pts[0][0], pts[0][1]), xytext=(3, nudge.get(key, 0)),
                             textcoords="offset points", fontsize=6.5, color=INK, va="center")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    fig.savefig(args.out, dpi=220)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
