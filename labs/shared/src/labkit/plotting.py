"""One matplotlib style for every lab figure.

Backend policy: scripts, tests and CI render headless with ``Agg``. Inside a
Jupyter kernel the backend is left alone, so ``plt.show()`` keeps working
inline. (Forcing ``Agg`` unconditionally used to make every notebook figure
disappear with a "FigureCanvasAgg is non-interactive" warning.)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import matplotlib


def _running_in_jupyter() -> bool:
    """Return true inside an IPython/Jupyter kernel."""
    return "ipykernel" in sys.modules


if not _running_in_jupyter() and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")  # Headless and deterministic; must run before pyplot import.

import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#1f4e79", "#c55a11", "#2e75b6", "#70ad47", "#7f6000", "#7030a0"]


def set_style() -> None:
    """Apply the shared, readable figure style."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "figure.autolayout": True,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
            "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        }
    )


def save_figure(fig: Any, path: str | Path, dpi: int = 150, close: bool = True) -> Path:
    """Save a figure at 150 dpi and (by default) close it.

    Args:
        fig: A matplotlib figure.
        path: Destination path; parent folders are created.
        dpi: Output resolution.
        close: Close the figure after saving. Pass ``False`` in a notebook when
            the same figure should still be shown inline.

    Returns:
        The written path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=dpi, bbox_inches="tight")
    if close:
        plt.close(fig)
    return destination


def plot_class_distribution(
    counts: dict[str, int],
    path: str | Path | None = None,
    title: str = "Images per class",
) -> Any:
    """Draw a simple class-balance bar chart.

    Args:
        counts: Mapping of class name to image count.
        path: Optional output path; when given the figure is saved and closed.
        title: Chart title.

    Returns:
        The written path when ``path`` is given, otherwise the figure.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    names = list(counts)
    values = [counts[name] for name in names]
    bars = ax.bar(names, values, color=PALETTE[: len(names)])
    ax.set_ylabel("Number of images")
    ax.set_title(title)
    ax.bar_label(bars, padding=2)
    ax.margins(y=0.15)
    if path:
        return save_figure(fig, path)
    return fig
