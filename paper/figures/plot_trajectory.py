"""Figure: what each schedule predicts along the sampling path, from the same noise.

Rows are schedules of one paper-scale NFT adapter (rollout 500, training seed 42): the base model, the full path, and
late activation at tau = 0.96 and 0.85. Columns are the endpoint prediction x0_hat = x_t - t v(x_t) at a few noise
levels and then the final sample. Each cell is framed in the color of the model that made that prediction, so the
cells that late activation leaves to the base model are gray.
Usage (from the repository root): python paper/figures/plot_trajectory.py IMAGE_DIR [INDEX:SEED ...]
IMAGE_DIR holds the PNGs and meta.json from diagnostics/trajectory_preview.py.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: E402

ROWS = (("0:0:1", "Base", None), ("0:1:1", "NFT", 1.0),
        ("0:0.96:1", "Ours\n$\\tau$ = 0.96", 0.96), ("0:0.85:1", "Ours\n$\\tau$ = 0.85", 0.85))
COLUMNS = (1.0, 0.97, 0.93, 0.85, 0.7, 0.0)  # noise levels shown; 0 is the final sample
SEEDS, PAD = 4, 4


def tile(image_dir, meta, index, gate, seed, t):
    """One cell of a preview grid: rows are seeds, columns the recorded noise levels and then the sample."""
    entry = meta["prompts"][str(index)]["schedules"][gate]
    levels = entry["t"]
    col = min(range(len(levels)), key=lambda k: abs(levels[k] - t))
    grid = np.asarray(Image.open(Path(image_dir) / entry["file"]).convert("RGB"))
    size = (grid.shape[0] - PAD) // SEEDS - PAD
    y, x = PAD + seed * (size + PAD), PAD + col * (size + PAD)
    return grid[y:y + size, x:x + size], levels[col]


def model_color(tau, t):
    """Which model made the prediction at noise level t: the gate keeps the adapter only where t <= tau."""
    if tau is None or (t > tau and t > 0):
        return style.BASE
    return style.NFT if tau == 1.0 else style.OURS


def main():
    image_dir = sys.argv[1]
    picks = [tuple(int(v) for v in a.split(":")) for a in sys.argv[2:]] or [(1119, 0), (1425, 1)]
    meta = json.loads((Path(image_dir) / "meta.json").read_text())
    style.setup(7)
    W = 6.875
    label_w, head_h, gap, pad = 0.36, 0.2, 0.12, 0.025
    cell = (W - label_w - gap * (len(picks) - 1)) / (len(picks) * len(COLUMNS))
    H = head_h + len(ROWS) * cell + 0.02
    fig = plt.figure(figsize=(W, H))
    for p, (index, seed) in enumerate(picks):
        x0 = label_w + p * (len(COLUMNS) * cell + gap)
        for c, t in enumerate(COLUMNS):
            for r, (gate, name, tau) in enumerate(ROWS):
                img, level = tile(image_dir, meta, index, gate, seed, t)
                y0 = H - head_h - (r + 1) * cell
                ax = fig.add_axes(((x0 + c * cell + pad) / W, (y0 + pad) / H, (cell - 2 * pad) / W, (cell - 2 * pad) / H))
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])
                color = model_color(tau, level)
                for side in ax.spines.values():
                    side.set_visible(True)
                    side.set_color(color)
                    side.set_linewidth(1.6)
                if p == 0 and c == 0:
                    fig.text(0.16 / W, (y0 + cell / 2) / H, name, rotation=90, ha="center", va="center", fontsize=6.3,
                             linespacing=1.15, multialignment="center")
            head = "sample" if t == 0 else f"$t$ = {level:.2f}"
            fig.text((x0 + (c + 0.5) * cell) / W, (H - head_h * 0.45) / H, head, ha="center", va="center",
                     fontsize=6.3, color=style.INK if t == 0 else style.MUTED)
    out = Path(__file__).with_name("trajectory")
    fig.savefig(out.with_suffix(".pdf"), dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
