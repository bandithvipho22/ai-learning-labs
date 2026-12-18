"""Figures for Module 2: samples, curves, activations, networks, comparisons and the AI map."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from labkit.plotting import PALETTE, save_figure, set_style
from matplotlib.patches import Circle


def _finish(fig: Any, path: str | Path | None, show: bool) -> Any:
    """Save to ``path`` when provided, display inline when ``show=True``."""
    written: Path | None = None
    if path is not None:
        written = save_figure(fig, path, close=not show)
    if show:
        plt.show()
        plt.close(fig)
    return written if written is not None else fig


def plot_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    path: str | Path | None = None,
    *,
    rows: int = 2,
    cols: int = 5,
    title: str = "Sample training images",
    show: bool = False,
) -> Any:
    """Plot a compact grid of ``uint8`` RGB images with class titles."""
    set_style()
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.2))
    flat_axes = np.atleast_1d(axes).ravel()
    count = min(len(flat_axes), len(images))
    for index in range(count):
        axis = flat_axes[index]
        axis.imshow(images[index])
        axis.set_title(str(class_names[int(labels[index])]), fontsize=9)
        axis.axis("off")
    for index in range(count, len(flat_axes)):
        flat_axes[index].axis("off")
    fig.suptitle(title, fontweight="bold")
    return _finish(fig, path, show)


def plot_training_curves(
    history: Sequence[dict[str, float]],
    path: str | Path | None = None,
    *,
    title: str = "Training loss and validation accuracy",
    show: bool = False,
) -> Any:
    """Plot train/validation loss and validation accuracy side by side."""
    if not history:
        raise ValueError("history must not be empty")
    set_style()
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    val_acc = [float(row["val_accuracy"]) * 100.0 for row in history]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    ax_loss.plot(epochs, train_loss, marker="o", color=PALETTE[0], label="Train loss")
    ax_loss.plot(epochs, val_loss, marker="s", color=PALETTE[1], label="Val loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.set_xticks(epochs)
    ax_loss.set_title("Loss")
    ax_loss.legend()

    ax_acc.plot(epochs, val_acc, marker="o", color=PALETTE[3], label="Val accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Validation accuracy (%)")
    ax_acc.set_xticks(epochs)
    ax_acc.set_ylim(0, 100)
    ax_acc.set_title("Validation accuracy")
    ax_acc.legend()

    fig.suptitle(title, fontweight="bold")
    return _finish(fig, path, show)


def plot_activation_functions(
    path: str | Path | None = None,
    *,
    show: bool = False,
    derivatives: bool = False,
) -> Any:
    """Draw ReLU, sigmoid and tanh on the same input range.

    Args:
        path: Optional PNG destination.
        show: Display inline in a notebook.
        derivatives: Add a second row with each function's derivative. It shows why
            sigmoid and tanh saturate (slope near 0) while ReLU keeps slope 1 for z > 0.
    """
    set_style()
    x = np.linspace(-6.0, 6.0, 400)
    sigmoid = 1.0 / (1.0 + np.exp(-x))
    curves = {
        "ReLU": (np.maximum(0.0, x), (x > 0).astype(float)),
        "Sigmoid": (sigmoid, sigmoid * (1.0 - sigmoid)),
        "Tanh": (np.tanh(x), 1.0 - np.tanh(x) ** 2),
    }
    rows = 2 if derivatives else 1
    fig, axes = plt.subplots(rows, 3, figsize=(10, 3.2 * rows), sharex=True, squeeze=False)
    for column, (name, (values, slope)) in enumerate(curves.items()):
        colour = PALETTE[column]
        top = axes[0][column]
        top.plot(x, values, color=colour, linewidth=2)
        top.set_title(name)
        top.set_ylabel("activation")
        if derivatives:
            bottom = axes[1][column]
            bottom.plot(x, slope, color=colour, linewidth=2, linestyle="--")
            bottom.set_title(f"{name} derivative")
            bottom.set_ylabel("slope")
            bottom.set_xlabel("weighted sum z")
        else:
            top.set_xlabel("weighted sum z")
        for axis in axes[:, column]:
            axis.axhline(0, color="black", linewidth=0.6)
            axis.axvline(0, color="black", linewidth=0.6)
    return _finish(fig, path, show)


def plot_per_class_accuracy(
    scores: dict[str, Sequence[float]],
    class_names: Sequence[str],
    path: str | Path | None = None,
    *,
    title: str = "Per-class validation accuracy",
    show: bool = False,
) -> Any:
    """Grouped bar chart: one group per class, one bar per approach.

    Args:
        scores: Mapping of approach name to one accuracy (0-1) per class.
        class_names: Class labels in label order.
        path: Optional PNG destination.
        title: Figure title.
        show: Display inline in a notebook.
    """
    if not scores:
        raise ValueError("scores must not be empty")
    set_style()
    fig, ax = plt.subplots(figsize=(max(7.0, len(class_names) * 1.6), 4.0))
    width = 0.8 / len(scores)
    positions = np.arange(len(class_names))
    for index, (name, values) in enumerate(scores.items()):
        heights = np.nan_to_num(np.asarray(values, dtype=float))
        ax.bar(
            positions + (index - (len(scores) - 1) / 2) * width,
            heights,
            width=width,
            label=name,
            color=PALETTE[index % len(PALETTE)],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(list(class_names))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy (recall)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return _finish(fig, path, show)


def plot_network_diagram(
    sizes: Sequence[int],
    path: str | Path | None = None,
    title: str = "Fully connected network",
    *,
    show: bool = False,
) -> Any:
    """Draw a network with one column of nodes per layer to scale."""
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
    return _finish(fig, path, show)


def plot_comparison(
    labels: Sequence[str],
    values: Sequence[float],
    path: str | Path | None = None,
    title: str = "Model comparison",
    ylabel: str = "Validation accuracy",
    percent: bool = True,
    *,
    show: bool = False,
) -> Any:
    """Draw a labelled bar chart for model comparisons."""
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
    return _finish(fig, path, show)


def plot_architecture_tradeoffs(
    rows: Sequence[dict[str, Any]],
    path: str | Path | None = None,
    *,
    title: str = "Accuracy vs parameters and wall-clock time",
    show: bool = False,
) -> Any:
    """Plot accuracy vs parameter count alongside training time per architecture."""
    if not rows:
        raise ValueError("rows must not be empty")
    set_style()
    fig, (ax_scatter, ax_time) = plt.subplots(1, 2, figsize=(10.0, 4.0))

    names = [str(row["architecture"]).upper() for row in rows]
    params_k = [float(row["parameters"]) / 1_000.0 for row in rows]
    accs = [float(row["val_accuracy"]) * 100.0 for row in rows]
    seconds = [float(row["seconds"]) for row in rows]

    for index, (name, pk, acc) in enumerate(zip(names, params_k, accs, strict=True)):
        colour = PALETTE[index % len(PALETTE)]
        ax_scatter.scatter([pk], [acc], s=140, color=colour, zorder=3)
        ax_scatter.annotate(
            name,
            (pk, acc),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
            fontweight="bold",
        )
    ax_scatter.set_xlabel("Parameters (thousands)")
    ax_scatter.set_ylabel("Validation accuracy (%)")
    ax_scatter.set_ylim(0, 100)
    ax_scatter.margins(x=0.2)
    ax_scatter.set_title("Accuracy vs model size")

    bars = ax_time.bar(names, seconds, color=PALETTE[: len(names)])
    ax_time.bar_label(bars, fmt="%.2fs", padding=2)
    ax_time.margins(y=0.18)
    ax_time.set_ylabel("Seconds")
    ax_time.set_title("Training wall-clock time")

    fig.suptitle(title, fontweight="bold")
    return _finish(fig, path, show)


def plot_ai_ml_dl(
    path: str | Path | None = None,
    *,
    show: bool = False,
) -> Any:
    """Draw AI ⊃ ML ⊃ DL as three nested circles."""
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
    return _finish(fig, path, show)
