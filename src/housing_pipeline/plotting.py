"""Shared matplotlib style so every figure in reports/ reads as one system."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are files, never windows

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#b8b8b8"

# One hue, light -> dark, for magnitude.
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "font.family": "DejaVu Sans",
            "lines.linewidth": 2.0,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def new_figure(width: float = 8.0, height: float = 4.5, **kwargs: object) -> tuple[Figure, Axes]:
    apply_style()
    fig, ax = plt.subplots(figsize=(width, height), **kwargs)
    return fig, ax


def save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def lira(value: float, _pos: object = None) -> str:
    """Axis formatter: 450000 -> 450k TL, 1200000 -> 1.2M TL."""
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.3g}M TL"
    return f"{value / 1_000:.0f}k TL"
