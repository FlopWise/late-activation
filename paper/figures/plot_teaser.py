"""Figure 1: late activation at a glance.

Left: two held-out prompts, four seeds each, from the same noise under four schedules of one paper-scale NFT adapter
(rollout 500, training seed 42): the base model, the full path, and the adapter switched on only for t <= 0.96 and
t <= 0.85. Top right: a 1-d illustration with exact flows (no training): sampling paths of a four-mode base model, of
its reward tilt (the role of the tuned adapter), and of late activation, which follows the base flow above tau and
the tilted flow below it; the reward, drawn at the right, mostly favors the upper side of every mode and slightly the
top mode. Bottom right: the trade-off on the same adapter, as in Figure 4 but relative to the full path: share of the
PickScore gain kept against the rise in CLIP diversity over NFT, for late activation and the schedules it is compared with
(held-out, 256 prompts x 4 seeds, means of training seeds 42 and 43).
Usage (from the repository root): python paper/figures/plot_teaser.py [IMAGE_DIR]
IMAGE_DIR holds the preview grids and meta.json from diagnostics/trajectory_preview.py; the last column is the sample.
"""

import json
import sys
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "heldout"
SEEDS = (42, 43)
PROMPTS = ((1119, "Two adorable cats. One black and white cat\nand one orange tabby"),
           (1425, "The universe is a spheroid region 705 meters\nin diameter by Clara Peeters"))
ROWS = (("0:0:1", "Base", style.BASE), ("0:1:1", "NFT", style.NFT),
        ("0:0.96:1", "Ours\n$\\tau$ = 0.96", style.OURS), ("0:0.85:1", "Ours\n$\\tau$ = 0.85", style.OURS_LIGHT))
FULL = "full_nft-s{}-500"
# (name, color, marker, dashed, tags from the weakest to the strongest adapter, ending at the full path)
FRONTIER = (
    ("Ours (1 pass)", style.OURS, "o", False, [f"gate_full_nft-s{{}}-500-0_{g}_1" for g in ("0.85", "0.9", "0.93", "0.96", "0.98")]),
    ("AIG-u (2 passes)", style.AIG_U, "v", False, [f"gate_full_nft-s{{}}-500-aigu_{p}" for p in ("0.5", "0.25")]),
    ("Velocity (2 passes)", style.WEIGHT, "s", False, [f"gate_full_nft-s{{}}-500-0_1_{w}" for w in ("0.5", "0.75")]),
    ("LoRA scale (1 pass)", style.WEIGHT, "s", True, [f"gate_full_nft-s{{}}-500-lora_0_1_{w}" for w in ("0.5", "0.75", "0.9")]),
    ("Early stopping", style.EARLY, "D", False, [f"full_nft-s{{}}-{r}" for r in (50, 100, 150, 200, 300, 400)]),
)


def summary(tag):
    return json.loads((RESULTS / f"h100-{tag}.summary.json").read_text())


def relative(tag):
    """(% of the full path's PickScore gain kept, % rise in CLIP diversity over the full path), means of the seeds."""
    base = summary("base-clip")["pickscore"]["mean"]
    full = [summary(FULL.format(s)) for s in SEEDS]
    runs = [summary(tag.format(s)) for s in SEEDS]
    gain = lambda rs: np.mean([r["pickscore"]["mean"] - base for r in rs])  # noqa: E731
    div = lambda rs: np.mean([r["clip_diversity"]["mean"] for r in rs])  # noqa: E731
    return float(100 * gain(runs) / gain(full)), float(100 * (div(runs) / div(full) - 1))


# the 1-d illustration: a four-mode base, a reward that mostly favors the upper side of each mode and slightly the top one
TOY_MU, TOY_S, TOY_ETA, TOY_TAU = (-7.5, -2.5, 2.5, 7.5), 0.7, 2.5, 0.65
TOY_X0 = np.linspace(-11, 11, 6001)


def toy_reward(x0):
    mu = np.asarray(TOY_MU)
    near = mu[np.abs(x0[:, None] - mu).argmin(axis=1)]
    return 0.15 * x0 + 0.5 * np.clip((x0 - near) / TOY_S, -1.5, 1.5)


def toy_paths(tilt_below, seeds=16, steps=400):
    """Exact rectified-flow paths from evenly spaced noise quantiles: v(x, t) = (x - E[x0 | x_t = x]) / t, with the
    base prior above tilt_below and the reward-tilted prior p(x0) exp(eta R(x0)) at or below it (-1: base flow only,
    1: tilted flow only)."""
    base = np.logaddexp.reduce(-0.5 * ((TOY_X0[:, None] - np.asarray(TOY_MU)) / TOY_S) ** 2, axis=1)
    tilted = base + TOY_ETA * toy_reward(TOY_X0)
    x = np.array([NormalDist().inv_cdf((i + 0.5) / seeds) for i in range(seeds)])
    ts = np.linspace(1, 0.002, steps)
    out = [x.copy()]
    for t0, t1 in zip(ts, ts[1:]):
        logp = tilted if t0 <= tilt_below else base
        w = logp[None, :] - (x[:, None] - (1 - t0) * TOY_X0[None, :]) ** 2 / (2 * t0 ** 2)
        w = np.exp(w - w.max(axis=1, keepdims=True))
        x = x - (t0 - t1) * (x - (w @ TOY_X0) / w.sum(axis=1)) / t0
        out.append(x.copy())
    return ts, np.array(out), np.exp(base - base.max())


def toy_panel(fig, box, title, color, tilt_below):
    ts, xs, dens = toy_paths(tilt_below)
    ax = fig.add_axes(box)
    ax.fill_betweenx(TOY_X0, 0, -0.16 * dens, color=style.BASE, alpha=0.3, lw=0)
    for k in range(xs.shape[1]):
        if 0 < tilt_below < 1:
            pre = ts > tilt_below
            ax.plot(ts[pre], xs[pre, k], color=style.BASE, lw=0.5)
            ax.plot(ts[~pre], xs[~pre, k], color=color, lw=0.5)
        else:
            ax.plot(ts, xs[:, k], color=color, lw=0.5)
    if 0 < tilt_below < 1:
        ax.axvline(tilt_below, color=style.MUTED, lw=0.5, ls=":")
        ax.text(tilt_below, -11.2, "$\\tau$", ha="center", va="top", fontsize=5.8, color=style.MUTED)
    ax.set_xlim(1, -0.17)
    ax.set_ylim(-10.5, 10.5)
    ax.set_axis_off()
    ax.set_title(title, fontsize=6, color=color, pad=2, fontweight="bold")
    return ax


def sample_row(image_dir, index, gate, seeds=4, gap=6):
    """The final samples (last column of the preview grid) of the four seeds, side by side."""
    meta = json.loads((Path(image_dir) / "meta.json").read_text())
    entry = meta["prompts"].get(str(index), {}).get("schedules", {}).get(gate)
    path = Path(image_dir) / entry["file"] if entry else Path("/nonexistent")
    if not path.exists():
        return np.full((256, 4 * 256 + 3 * gap, 3), 0.85)
    grid = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    pad, size = 4, (grid.shape[0] - 4) // seeds - 4
    cols = (grid.shape[1] - pad) // (size + pad)
    x = pad + (cols - 1) * (size + pad)
    tiles = [np.asarray(Image.fromarray((grid[pad + r * (size + pad):pad + r * (size + pad) + size, x:x + size] * 255)
                                        .astype(np.uint8)).resize((256, 256), Image.LANCZOS), dtype=np.float32) / 255
             for r in range(seeds)]
    white = np.ones((256, gap, 3))
    return np.concatenate([part for t in tiles for part in (t, white)][:-1], axis=1)


def main():
    image_dir = sys.argv[1] if len(sys.argv) > 1 else None
    style.setup(7)
    W, H = 6.875, 2.42
    fig = plt.figure(figsize=(W, H))
    # left: image rows, one axes per (prompt, schedule)
    label_w, top, title_h = 0.27, 0.02, 0.16
    cell = (H - top - title_h - 0.04) / len(ROWS)
    strip_w = cell * (4 * 256 + 18) / 256
    gap = 0.07
    for p, (index, text) in enumerate(PROMPTS):
        x0 = label_w + p * (strip_w + gap)
        fig.text((x0 + strip_w / 2) / W, 1 - (top + title_h * 0.45) / H, f"“{text}”", ha="center",
                 va="center", fontsize=5.6, style="italic", color=style.MUTED, wrap=False)
        for r, (gate, name, color) in enumerate(ROWS):
            y0 = H - top - title_h - (r + 1) * cell
            ax = fig.add_axes((x0 / W, (y0 + 0.012) / H, strip_w / W, (cell - 0.024) / H))
            ax.imshow(sample_row(image_dir, index, gate) if image_dir else np.full((256, 1042, 3), 0.85))
            ax.set_axis_off()
            if p == 0:
                fig.text((label_w - 0.13) / W, (y0 + cell / 2) / H, name, rotation=90, ha="center", va="center",
                         fontsize=6.3, color=style.INK, linespacing=1.15, multialignment="center")
                fig.patches.append(Rectangle(((label_w - 0.035) / W, (y0 + 0.03) / H), 0.012 / W, (cell - 0.06) / H,
                                             transform=fig.transFigure, color=color, lw=0))
    # right: the schedule on the sampling grid, then the share of the change that remains
    rx = label_w + 2 * strip_w + gap + 0.36
    rw = W - rx - 0.08
    toy_h, toy_top = 0.8, top + 0.14
    toy_w = (rw - 0.2) / 3
    for i, (title, color, below) in enumerate((("Base", style.BASE, -1.0), ("NFT", style.NFT, 1.0),
                                               ("Ours", style.OURS, TOY_TAU))):
        toy_panel(fig, ((rx + i * (toy_w + 0.03)) / W, (H - toy_top - toy_h) / H, (toy_w - 0.03) / W, toy_h / H),
                  title, color, below)
    rax = fig.add_axes(((rx + 3 * (toy_w + 0.03) - 0.01) / W, (H - toy_top - toy_h) / H, 0.17 / W, toy_h / H))
    rax.plot(toy_reward(TOY_X0), TOY_X0, color=style.INK, lw=0.6)
    rax.set_ylim(-10.5, 10.5)
    rax.set_axis_off()
    rax.set_title("reward", fontsize=5.6, color=style.MUTED, pad=2)
    fig.text((rx + 1.5 * toy_w) / W, (H - toy_top - toy_h - 0.1) / H,
             "$t$: 1 (noise) $\\rightarrow$ 0 (image)", ha="center", va="top", fontsize=5.6, color=style.MUTED)
    ax = fig.add_axes((rx / W, 0.33 / H, rw / W, (H - toy_top - toy_h - 0.33 - 0.36) / H))
    style.grid(ax)
    for i, (name, color, marker, dashed, tags) in enumerate(FRONTIER):
        ours = i == 0
        xs, ys = zip(*([relative(t) for t in tags] + [(100.0, 0.0)]))
        ax.plot(xs, ys, color=color, marker=marker, markersize=3.0 if ours else 2.4, linewidth=1.8 if ours else 0.9,
                linestyle="--" if dashed else "-", zorder=5 if ours else 3, label=name,
                markerfacecolor="white" if dashed else color, markeredgecolor=color if dashed else "white",
                markeredgewidth=0.6 if dashed else 0.3)
        print(name, [(round(x, 1), round(y, 1)) for x, y in zip(xs, ys)])
    ax.plot([100], [0], marker="*", markersize=6.5, color=style.NFT, markeredgecolor="white", markeredgewidth=0.4,
            zorder=6, linestyle="none")
    ax.annotate("NFT", (100, 0), xytext=(0, -4), textcoords="offset points", ha="center", va="top", fontsize=5.6,
                color=style.NFT, fontweight="bold")
    x, y = relative("gate_full_nft-s{}-500-0_0.85_1")
    ax.annotate("$\\tau$ = 0.85", (x, y), xytext=(3, 1), textcoords="offset points", ha="left", va="bottom", fontsize=5.6,
                color=style.OURS)
    x, y = relative("gate_full_nft-s{}-500-0_0.96_1")  # labeled from the empty space above the curve
    ax.annotate("$\\tau$ = 0.96", (x, y), xytext=(97.5, 52), textcoords="data", ha="center", va="bottom", fontsize=5.6,
                color=style.OURS, arrowprops=dict(arrowstyle="-", color=style.OURS, linewidth=0.5, shrinkA=1, shrinkB=2))
    ax.set_xlim(57, 102)
    ax.set_ylim(-16, 88)
    ax.spines["left"].set_bounds(0, 75)
    ax.spines["bottom"].set_bounds(75, 100)
    ax.set_xticks([80, 90, 100])
    ax.set_yticks([0, 25, 50, 75])
    ax.set_xlabel("Reward gain kept (%)")
    ax.set_ylabel("CLIP div. over NFT (%)")
    ax.legend(loc="lower left", frameon=False, fontsize=5.2, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25,
              handletextpad=0.4)  # the left of the panel is empty: every schedule keeps at least 78% of the gain
    out = Path(__file__).with_name("teaser")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
