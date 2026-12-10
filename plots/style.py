"""Typography, colors, sizing and deterministic export for every paper figure."""
from pathlib import Path

import matplotlib as mpl

COLUMN = 3.25  # inches
PANEL = .48 * COLUMN  # Figure 3's two horizontal subfigures
FONT = 8
SMALL = 7
TICK = 6
BLUE = "#32658a"
ORANGE = "#c47c38"
RED = "#bd5555"


def setup():
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT,
        "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": SMALL,
        "mathtext.fontset": "dejavuserif", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .6,
        "lines.linewidth": 1.1, "patch.linewidth": .5,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 240,
    })


def axes(ax, *, xlabel=FONT, ylabel=SMALL):
    ax.xaxis.label.set_size(xlabel)
    ax.yaxis.label.set_size(ylabel)
    ax.tick_params(labelsize=TICK)


def save(fig, output, name):
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Tight bounding boxes would change the physical column width.
    for extension in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {}
        fig.savefig(output / f"{name}.{extension}", metadata=metadata)
    plt.close(fig)
