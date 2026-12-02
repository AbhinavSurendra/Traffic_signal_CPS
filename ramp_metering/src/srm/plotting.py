"""Shared figure style for reports: thin marks, recessive axes, fixed series order.

Series colors follow a fixed categorical order (validated for color-vision
deficiency; several slots sit below 3:1 contrast on white, so every figure
ships with a legend and the experiment writes a table next to it).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BAND = "#cce3fd"            # sequential blue, step 100 (tube fill)
REFERENCE = "#666666"       # reference lines (storage limit, critical density)

# Sequential blue ramp, light -> dark (magnitude: density / critical density)
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
        "text.color": INK,
    })
