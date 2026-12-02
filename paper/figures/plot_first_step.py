"""Supplementary figure: the prediction at pure noise, base model against NFT, for every prompt the previews rendered.

Each row is one prompt; the left block is the base model's endpoint prediction x0_hat = x_1 - v(x_1, 1) for four seeds,
the right block NFT's (paper scale, rollout 500, training seed 42), from the same noise.
Usage (from the repository root): python paper/figures/plot_first_step.py IMAGE_DIR
IMAGE_DIR holds the PNGs or JPEGs and meta.json from diagnostics/trajectory_preview.py.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import style  # noqa: E402

BLOCKS = (("0:0:1", "Base model", style.BASE), ("0:1:1", "NFT", style.NFT))
SEEDS, PAD = 4, 4


def first(image_dir, entry, seed):
    """The t = 1 cell (first column) of one seed's row in a preview grid."""
    grid = np.asarray(Image.open(Path(image_dir) / entry["file"]).convert("RGB"))
    size = (grid.shape[0] - PAD) // SEEDS - PAD
    y = PAD + seed * (size + PAD)
    return grid[y:y + size, PAD:PAD + size]


def main():
    image_dir = sys.argv[1]
    meta = json.loads((Path(image_dir) / "meta.json").read_text())
    prompts = list(meta["prompts"].items())
    style.setup(7)
    W, label_w, gap, head_h, pad = 6.875, 1.6, 0.12, 0.2, 0.02
    cell = (W - label_w - gap) / (len(BLOCKS) * SEEDS)
    H = head_h + len(prompts) * cell + 0.02
    fig = plt.figure(figsize=(W, H))
    for b, (gate, name, color) in enumerate(BLOCKS):
        x0 = label_w + b * (SEEDS * cell + gap)
        fig.text((x0 + SEEDS * cell / 2) / W, (H - head_h * 0.45) / H, f"{name}, $t$ = 1", ha="center", va="center",
                 fontsize=6.5, color=color)
        for r, (index, prompt) in enumerate(prompts):
            entry = prompt["schedules"][gate]
            assert entry["t"][0] == 1.0, entry["t"]
            y0 = H - head_h - (r + 1) * cell
            for s in range(SEEDS):
                ax = fig.add_axes(((x0 + s * cell + pad) / W, (y0 + pad) / H, (cell - 2 * pad) / W,
                                   (cell - 2 * pad) / H))
                ax.imshow(first(image_dir, entry, s))
                ax.set_axis_off()
            if b == 0:
                text = " ".join(prompt["text"].split(",")[0].split())
                text = text if len(text) <= 42 else text[:40].rsplit(" ", 1)[0] + "…"
                fig.text((label_w - 0.06) / W, (y0 + cell / 2) / H, f"“{text}”", ha="right", va="center", fontsize=5.8,
                         style="italic", color=style.MUTED)
    out = Path(__file__).with_name("first_step")
    fig.savefig(out.with_suffix(".pdf"), dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=200)


if __name__ == "__main__":
    main()
