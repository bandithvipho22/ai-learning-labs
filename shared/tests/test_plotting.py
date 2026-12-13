"""Tests for plotting helpers."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from labkit.plotting import plot_class_distribution, save_figure, set_style


def test_save_figure_writes_png(tmp_path: Path):
    import matplotlib.pyplot as plt

    set_style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [1, 0])
    path = save_figure(fig, tmp_path / "figures" / "line.png")
    assert path.exists()
    assert path.stat().st_size > 0


def test_plot_class_distribution(tmp_path: Path):
    path = plot_class_distribution({"cat": 5, "dog": 7}, tmp_path / "counts.png")
    assert path.exists()
