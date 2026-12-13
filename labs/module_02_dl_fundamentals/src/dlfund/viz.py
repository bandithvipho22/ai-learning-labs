"""Figures for Module 2: activations, networks, comparisons and the AI map."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from labkit.plotting import PALETTE, save_figure, set_style
from matplotlib.patches import Circle


def plot_activation_functions(path: str | Path) -> Path:
    """Draw ReLU, sigmoid and tanh on the same input range.

    Args:
        path: Destination PNG path.

    Returns:
        The written path.
    """
    set_style()
    x = np.linspace(-6.0, 6.0, 400)
    curves = {
        "ReLU": np.maximum(0.0, x),
        "Sigmoid": 1.0 / (1.0 + np.exp(-x)),
        "Tanh": np.tanh(x),
    }
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharex=True)
    for axis, (name, values) in zip(axes, curves.items(), strict=True):
        axis.plot(x, values, color=PALETTE[list(curves).index(name)], linewidth=2)
        axis.axhline(0, color="black", linewidth=0.6)
        axis.axvline(0, color="black", linewidth=0.6)
        axis.set_title(name)
        axis.set_xlabel("weighted sum z")
        axis.set_ylabel("activation")
    return save_figure(fig, path)


def plot_network_diagram(
    sizes: Sequence[int],
    path: str | Path,
    title: str = "Fully connected network",
) -> Path:
    """Draw a network with one column of nodes per layer.

    Node count is drawn to scale: a wider layer is physically taller.

    Args:
        sizes: Layer widths, including input and output.
        path: Destination PNG path.
        title: Figure title.

    Returns:
        The written path.

    Raises:
        ValueError: If fewer than two layers are supplied.
    """
    if len(sizes) < 2:
        raise ValueError("need at least two layers to draw a network")
    set_style()
    largest = max(sizes)
    fig, ax = plt.subplots(figsize=(max(6.0, len(sizes) * 1.6), max(4.0, largest * 0.32)))
    positions: list[list[tuple[float, float]]] = []
    for layer_index, width in enumerate(sizes):
        offset = (largest - width) / 2.0
        positions.append([(float(layer_index), offset + node) for node in range(width)])

    for left, right in zip(positions[:-1], positions[1:], strict=True):
        for x1, y1 in left:
            for x2, y2 in right:
                ax.plot([x1, x2], [y1, y2], color="#b7c4d4", linewidth=0.5, alpha=0.5)

    for layer_index, (layer, width) in enumerate(zip(positions, sizes, strict=True)):
        xs = [point[0] for point in layer]
        ys = [point[1] for point in layer]
        ax.scatter(xs, ys, s=160, color=PALETTE[layer_index % len(PALETTE)], zorder=3)
        label = (
            "Input"
            if layer_index == 0
            else ("Output" if layer_index == len(sizes) - 1 else "Hidden")
        )
        ax.text(layer_index, -0.9, f"{label}\n{width}", ha="center", va="top", fontsize=9)

    ax.set_xlim(-0.5, len(sizes) - 0.5)
    ax.set_ylim(-1.8, largest + 0.5)
    ax.set_title(title)
    ax.axis("off")
    return save_figure(fig, path)


def plot_comparison(
    labels: Sequence[str],
    values: Sequence[float],
    path: str | Path,
    title: str,
    ylabel: str = "Validation accuracy",
    percent: bool = True,
) -> Path:
    """Draw a labelled bar chart for model comparisons.

    Args:
        labels: Bar labels.
        values: Bar heights.
        path: Destination PNG path.
        title: Figure title.
        ylabel: Y-axis label.
        percent: Format values as percentages when true.

    Returns:
        The written path.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    bars = ax.bar(labels, values, color=PALETTE[: len(labels)])
    if percent:
        ax.set_ylim(0, 1.0)
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=2)
    else:
        ax.bar_label(bars, fmt="%.0f", padding=2)
        ax.margins(y=0.15)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=15)
    return save_figure(fig, path)


def plot_ai_ml_dl(path: str | Path) -> Path:
    """Draw AI ⊃ ML ⊃ DL as three nested circles.

    Args:
        path: Destination PNG path.

    Returns:
        The written path.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(7.0, 6.0))
    rings = [
        ("Artificial intelligence", 3.0, PALETTE[2], "rules, search, planning, language"),
        ("Machine learning", 2.1, PALETTE[3], "learn rules from labelled examples"),
        ("Deep learning", 1.2, PALETTE[1], "many-layer neural networks"),
    ]
    for index, (name, radius, colour, detail) in enumerate(rings):
        circle = Circle(
            (0, 0),
            radius,
            facecolor=colour,
            edgecolor="white",
            alpha=0.25 + 0.15 * (2 - index),
            linewidth=2,
        )
        ax.add_patch(circle)
        ax.text(
            0,
            radius - 0.28,
            name,
            ha="center",
            va="top",
            fontsize=12,
            fontweight="bold",
            color=PALETTE[0],
        )
        ax.text(0, radius - 0.55, detail, ha="center", va="top", fontsize=8, color="#333333")

    ax.text(0, -0.15, "examples → loss → weights", ha="center", fontsize=9, style="italic")
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-3.3, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("AI contains ML; ML contains DL")
    return save_figure(fig, path)
