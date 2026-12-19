"""Shared plotting style for the N-10.1 CPT report."""
import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK = "#111827"
MUTED = "#6b7280"
GRID = "#d1d5db"
ACCENT = "#e11d48"
PANEL = "#f8fafc"

# order: soft/loose -> stiff/dense
FACIES_COLORS = ["#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"]
FACIES_NAMES = ["F1 very soft / loose", "F2 soft", "F3 medium dense",
                "F4 dense", "F5 very dense", "F6 extremely dense"]

CMAP_FACIES = mpl.colors.ListedColormap(FACIES_COLORS)
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#0b1d3a", "#1e3a8a", "#2563eb", "#38bdf8", "#a7f3d0", "#fde68a"])


def apply():
    mpl.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 8.2,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 7.4,
        "mathtext.fontset": "dejavusans",
        "figure.facecolor": "white",
    })


def ic_of(qtn, fr):
    return np.sqrt((3.47 - np.log10(qtn)) ** 2 + (np.log10(fr) + 1.22) ** 2)


def fr_of(qtn, ic):
    """Friction ratio [%] on a constant-Ic contour (NaN where undefined)."""
    d = ic ** 2 - (3.47 - np.log10(qtn)) ** 2
    with np.errstate(invalid="ignore"):
        return np.where(d >= 0, 10 ** (-1.22 + np.sqrt(np.maximum(d, 0))), np.nan)


def caption(ax, text, loc="lower left", size=7):
    ax.annotate(text, xy=(0.012, 0.012) if loc.startswith("lower") else (0.012, 0.985),
                xycoords="axes fraction", va="bottom" if loc.startswith("lower") else "top",
                ha="left", fontsize=size, color=MUTED)
