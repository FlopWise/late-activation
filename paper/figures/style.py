"""Shared look of the paper's plots: one font, one color per method or quantity, recessive axes and grid.

Colors are from the Okabe-Ito set, which stays distinguishable under the common color-vision deficiencies; every series
also has its own marker or line style, so no plot depends on color alone.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#e6e6e6"
BASE = "#8c8c8c"         # base model, adapter off
NFT = "#0072B2"          # the tuned adapter on the full path
OURS = "#D55E00"         # late activation
OURS_LIGHT = "#F2B48C"   # late activation at a lower threshold, or the adapter's region in schematics
WEIGHT = "#56B4E9"       # velocity weight
AIG_T = "#009E73"        # AIG on the noise level
AIG_U = "#CC79A7"        # AIG on the step fraction
EARLY = "#4d4d4d"        # early stopping
ART = "#E69F00"           # ART (its own hue: green is AIG on the noise level)


def setup(size=7):
    # Liberation Sans (metric-compatible with Arial, SIL OFL) from DIFFRL_FONTS: a TrueType face, so the PDFs embed it
    # cleanly as Type 42; system OpenType faces such as Nimbus Sans are CFF and embed with a type mismatch
    for path in Path(os.environ.get("DIFFRL_FONTS", "/nonexistent")).glob("LiberationSans-*.ttf"):
        font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans", "font.size": size, "axes.titlesize": size, "axes.labelsize": size,
        "xtick.labelsize": size - 0.5, "ytick.labelsize": size - 0.5, "legend.fontsize": size - 0.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42,
        "savefig.dpi": 300,
    })


def grid(ax):
    ax.grid(color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
