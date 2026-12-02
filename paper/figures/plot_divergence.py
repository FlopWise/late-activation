"""Figure: where the tuned models change latent entropy, by noise level, paper-scale NFT and ART at rollout 500.

Left: the direct term of the entropy budget, E_{p'_t}[div D] with D = v_base - v_theta, on the tuned path. Right: the
total entropy change accumulated from t = 1 down to t, -int_t^1 (E_{p'}[div v'] - E_p[div v_base]) ds, against the base
path from the same noise. Hutchinson estimates from results/divergence (32 prompts x 4 seeds, 2 probes per step).
Usage (from the repository root): python paper/figures/plot_divergence.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "divergence"
SERIES = (("NFT", style.NFT, "full_nft-s{}-500"), ("ART", style.ART, "full_art-s{}-500"))
SEEDS = (42, 43)


def main():
    base_path = json.loads((RESULTS / "full_nft-s42-500-basepath.json").read_text())["base"]["mean"]
    style.setup(7)
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7))
    for name, color, tag in SERIES:
        for i, seed in enumerate(SEEDS):
            d = json.loads((RESULTS / f"{tag.format(seed)}.json").read_text())
            t, dt = d["t"], d["dt"]
            direct = [v / 1e3 for v in d["displacement"]["mean"]]
            total, acc = [], 0.0
            for tuned, base, h in zip(d["tuned"]["mean"], base_path, dt):
                acc -= (tuned - base) * h / 1e3
                total.append(acc)
            kw = dict(color=color, linewidth=1.2, linestyle="-" if i == 0 else "--", label=name if i == 0 else None)
            axes[0].plot(t, direct, **kw)
            axes[1].plot([tt - h for tt, h in zip(t, dt)], total, **kw)
    for ax, label in zip(axes, (r"$\mathbb{E}[\nabla\!\cdot D]$ ($10^3$)", r"$\Delta H$ so far ($10^3$ nats)")):
        ax.axhline(0, color=style.MUTED, linewidth=0.6)
        for tau in (0.96, 0.85):
            ax.axvline(tau, color=style.MUTED, linewidth=0.6, linestyle=":", zorder=1)
        ax.set_xlim(1.0, 0.0)
        ax.set_xlabel("Noise level $t$")
        ax.set_ylabel(label)
        style.grid(ax)
    for tau in (0.96, 0.85):  # label the two thresholds along their lines, where the plot is empty
        axes[0].text(tau - 0.012, -9.6, f"$\\tau$ = {tau}", rotation=90, ha="left", va="bottom", fontsize=5.4,
                     color=style.MUTED)
    axes[0].text(0.62, 6.0, "ART", color=style.ART, fontsize=6.5, fontweight="bold", ha="center")
    axes[0].text(0.62, -4.4, "NFT", color=style.NFT, fontsize=6.5, fontweight="bold", ha="center")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    out = Path(__file__).with_name("divergence")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
