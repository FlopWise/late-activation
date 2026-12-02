"""Figure: how the seeds of a prompt separate along the sampling path, base model vs NFT vs late activation.

Left: seed spread of the endpoint predictions at the layout scale (8 x 8 block means). Middle: the same for the states x_t.
Right: layout content of the prediction the seeds share (their mean), with each channel's spatial mean removed.
Paper-scale NFT seeds 42 (solid) and 43 (dashed) after 500 rollouts, 32 held-out prompts x 4 seeds, from
results/review/spread (visual_rl.diagnostics.prediction_spread). Prints the numbers quoted in the text.
Usage (from the repository root): python paper/figures/plot_spread.py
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
RESULTS = ROOT / "results" / "review" / "spread"
SEEDS = (42, 43)
SERIES = (("Base model", style.BASE, "0:0:1"), ("NFT", style.NFT, "0:1:1"), (r"$\tau = 0.96$", style.OURS, "0:0.96:1"),
          (r"$\tau = 0.85$", style.OURS_LIGHT, "0:0.85:1"))
PANELS = (("pred_spread_coarse", "Seed spread of $\\hat x_0$ (layout)"), ("state_spread_coarse", "Seed spread of $x_t$ (layout)"),
          ("shared_layout", "Layout in the shared $\\hat x_0$"))


def main():
    style.setup(7)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.9))
    for i, seed in enumerate(SEEDS):
        d = json.loads((RESULTS / f"nft-s{seed}.json").read_text())["summary"]["schedules"]
        for name, color, gate in SERIES:
            if gate == "0:0:1" and i > 0:  # the base model does not depend on the checkpoint
                continue
            s = d[gate]
            for ax, (key, _) in zip(axes, PANELS):
                ax.plot(s["t"], s[key], color=color, linewidth=1.2, linestyle="-" if i == 0 else "--",
                        label=name if i == 0 else None)
            at = {t: min(range(len(s["t"])), key=lambda k: abs(s["t"][k] - t)) for t in (1.0, 0.93, 0.85, 0.5)}
            print(f"s{seed} {gate:9s} " + " ".join(
                f"{key} " + " ".join(f"t={s['t'][k]:.2f}:{s[key][k]:.3f}" for k in at.values()) for key, _ in PANELS) +
                f" | final coarse {s['final_spread_coarse']['mean']:.3f} final layout {s['final_layout']['mean']:.3f}"
                f" first_kept {s['first_kept']['mean']:.2f}+-{s['first_kept']['sem']:.2f}")
    for ax, (_, label) in zip(axes, PANELS):
        for tau in (0.96, 0.85):
            ax.axvline(tau, color=style.MUTED, linewidth=0.6, linestyle=":", zorder=1)
        ax.set_xlim(1.0, 0.0)
        ax.set_xlabel("Noise level $t$")
        ax.set_ylabel(label)
        style.grid(ax)
    axes[1].legend(frameon=False, fontsize=5.8, loc="upper left", handlelength=1.4)  # empty above the curves
    fig.tight_layout(pad=0.3, w_pad=0.8)
    out = Path(__file__).with_name("spread")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
