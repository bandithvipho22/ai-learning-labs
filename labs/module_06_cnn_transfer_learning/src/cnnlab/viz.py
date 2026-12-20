"""Shared visualization figures for Module 6 CNN labs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from labkit.plotting import PALETTE, save_figure, set_style


def _subplot_grid(count: int, max_cols: int, cell_size: float) -> tuple[plt.Figure, np.ndarray]:
    columns = min(max_cols, count)
    rows = (count + columns - 1) // columns
    set_style()
    fig, axes = plt.subplots(rows, columns, figsize=(cell_size * columns, cell_size * rows))
    axes_array = np.atleast_1d(axes).ravel()
    for axis in axes_array:
        axis.axis("off")
    return fig, axes_array


def plot_activation_functions(path: str | Path) -> Path:
    """Plot ReLU, LeakyReLU, tanh, and sigmoid alongside their gradients."""
    set_style()
    z = torch.linspace(-5, 5, 400, requires_grad=True)
    activations = {
        "ReLU": torch.relu(z),
        "LeakyReLU": torch.nn.functional.leaky_relu(z, 0.1),
        "tanh": torch.tanh(z),
        "sigmoid": torch.sigmoid(z),
    }
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    z_values = z.detach().numpy()
    for axis, (name, values) in zip(axes.ravel(), activations.items(), strict=True):
        gradient = torch.autograd.grad(values.sum(), z, retain_graph=False)[0]
        axis.plot(z_values, values.detach().numpy(), color=PALETTE[0], label="output")
        axis.plot(
            z_values, gradient.detach().numpy(), color=PALETTE[1], linestyle="--", label="slope"
        )
        axis.set_title(name)
        axis.set_xlabel("input z")
        axis.legend()
    fig.suptitle("Activation functions and their gradients")
    return save_figure(fig, path)


def plot_learning_curves(
    history: list[dict[str, float]],
    path: str | Path,
    title: str = "Training curves",
) -> Path:
    """Plot training and validation loss and accuracy per epoch."""
    if not history:
        raise ValueError("history is empty")
    set_style()
    epochs = [row["epoch"] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.plot(epochs, [row["train_loss"] for row in history], marker="o", label="train")
    left.plot(epochs, [row["val_loss"] for row in history], marker="s", label="validation")
    left.set_xlabel("epoch")
    left.set_ylabel("loss")
    left.set_title("Loss")
    left.legend()

    right.plot(epochs, [row["train_accuracy"] for row in history], marker="o", label="train")
    right.plot(epochs, [row["val_accuracy"] for row in history], marker="s", label="validation")
    right.set_xlabel("epoch")
    right.set_ylabel("accuracy")
    right.set_ylim(0, 1.02)
    right.set_title("Accuracy")
    right.legend()
    fig.suptitle(title)
    return save_figure(fig, path)


def plot_confusion_matrix(
    predictions: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    class_names: list[str],
    path: str | Path,
) -> Path:
    """Plot a confusion matrix of predicted versus true class counts."""
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(
        np.asarray(targets), np.asarray(predictions), labels=list(range(len(class_names)))
    )
    set_style()
    size = max(4.0, 0.55 * len(class_names) + 1.5)
    fig, axis = plt.subplots(figsize=(size, size))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title("Confusion matrix")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            axis.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    return save_figure(fig, path)


def plot_filters(
    model: nn.Module,
    path: str | Path,
    layer_name: str = "features.0",
    max_filters: int = 16,
) -> Path:
    """Visualize first layer convolution filters normalized to unit display range."""
    layers = dict(model.named_modules())
    if layer_name not in layers or not isinstance(layers[layer_name], nn.Conv2d):
        raise ValueError(f"{layer_name} is not a Conv2d layer")
    weights = layers[layer_name].weight.detach().cpu()[:max_filters]
    flat = weights.flatten(1)
    low = flat.min(dim=1).values.view(-1, 1, 1, 1)
    high = flat.max(dim=1).values.view(-1, 1, 1, 1)
    shown = (weights - low) / (high - low).clamp_min(1e-6)

    count = shown.shape[0]
    fig, axes_array = _subplot_grid(count, max_cols=8, cell_size=1.6)
    for index in range(count):
        axes_array[index].imshow(shown[index].permute(1, 2, 0).numpy())
        axes_array[index].set_title(f"filter {index}", fontsize=8)
    fig.suptitle(f"First-layer filters ({layer_name})")
    return save_figure(fig, path)


def plot_feature_maps(
    model: nn.Module,
    image: torch.Tensor,
    path: str | Path,
    layer_name: str = "features.0",
    max_maps: int = 16,
) -> Path:
    """Capture and display output activation maps from one convolutional layer."""
    layers = dict(model.named_modules())
    if layer_name not in layers:
        raise ValueError(f"unknown layer {layer_name}")
    captured: list[torch.Tensor] = []

    def hook(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        captured.append(output.detach())

    handle = layers[layer_name].register_forward_hook(hook)
    model.eval()
    batch = image.unsqueeze(0) if image.dim() == 3 else image
    with torch.no_grad():
        model(batch)
    handle.remove()
    if not captured:
        raise RuntimeError(f"no output captured from {layer_name}")

    maps = captured[0][0].cpu()
    count = min(max_maps, maps.shape[0])
    fig, axes_array = _subplot_grid(count, max_cols=4, cell_size=2.0)
    for index in range(count):
        axes_array[index].imshow(maps[index].numpy(), cmap="viridis")
        axes_array[index].set_title(f"channel {index}", fontsize=8)
    fig.suptitle(f"Feature maps from {layer_name}")
    return save_figure(fig, path)


def plot_lr_sweep(
    learning_rates: list[float],
    losses: list[float],
    path: str | Path,
    title: str = "Learning-rate sweep",
) -> Path:
    """Plot final validation loss across logarithmic learning rates."""
    set_style()
    fig, axis = plt.subplots(figsize=(7, 3.8))
    axis.plot(learning_rates, losses, marker="o", color=PALETTE[0])
    axis.set_xscale("log")
    axis.set_xlabel("learning rate (log scale)")
    axis.set_ylabel("final validation loss")
    axis.set_title(title)
    best = int(np.argmin(losses))
    axis.scatter([learning_rates[best]], [losses[best]], color=PALETTE[1], zorder=3)
    axis.annotate(
        f"best {learning_rates[best]:.1e}",
        (learning_rates[best], losses[best]),
        textcoords="offset points",
        xytext=(6, 8),
    )
    return save_figure(fig, path)


def plot_comparison(metrics: dict[str, dict[str, float]], path: str | Path) -> Path:
    """Compare models across validation accuracy, trainable parameters, and runtime."""
    names = list(metrics)
    accuracy = [metrics[name].get("accuracy", 0.0) for name in names]
    parameters = [metrics[name].get("trainable_parameters", 0.0) for name in names]
    seconds = [metrics[name].get("seconds", 0.0) for name in names]

    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for axis, values, title, unit in (
        (axes[0], accuracy, "Validation accuracy", ""),
        (axes[1], parameters, "Trainable parameters", ""),
        (axes[2], seconds, "Training time", "s"),
    ):
        bars = axis.bar(names, values, color=PALETTE[: len(names)])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        if title == "Validation accuracy":
            axis.set_ylim(0, 1.05)
        labels = [
            f"{value:.2f}" if title == "Validation accuracy" else f"{value:,.0f}"
            for value in values
        ]
        axis.bar_label(bars, labels=labels, padding=2, fontsize=8)
        if unit:
            axis.set_ylabel(unit)
    fig.suptitle("SmallCNN versus transfer learning")
    return save_figure(fig, path)


def plot_gradient_descent(
    histories: dict[float, list[float]],
    target: float,
    path: str | Path,
) -> Path:
    """Plot log loss trajectories across step sizes toward target minimum."""
    set_style()
    fig, axis = plt.subplots(figsize=(7, 3.8))
    for (lr, losses), colour in zip(histories.items(), PALETTE, strict=False):
        axis.plot(
            range(len(losses)), losses, marker="o", markersize=3, color=colour, label=f"lr={lr}"
        )
    axis.set_yscale("log")
    axis.set_xlabel("step")
    axis.set_ylabel("loss (log scale)")
    axis.set_title(f"Gradient descent towards w={target}")
    axis.legend()
    return save_figure(fig, path)


DEMO_CURVES: dict[str, dict[str, list[float]]] = {
    "underfitting": {
        "train": [2.30, 2.29, 2.28, 2.27],
        "val": [2.31, 2.30, 2.29, 2.28],
    },
    "overfitting": {
        "train": [0.90, 0.45, 0.20, 0.05],
        "val": [0.95, 0.55, 0.70, 0.95],
    },
    "healthy": {
        "train": [0.95, 0.55, 0.34, 0.25],
        "val": [0.98, 0.59, 0.38, 0.31],
    },
}


def plot_demo_curves(output_dir: str | Path) -> Path:
    """Plot canonical underfit, overfit, and healthy learning curves."""
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for axis, (label, curve), colour in zip(axes, DEMO_CURVES.items(), PALETTE, strict=False):
        epochs = range(1, len(curve["train"]) + 1)
        axis.plot(epochs, curve["train"], marker="o", color=colour, label="train")
        axis.plot(
            epochs, curve["val"], marker="s", linestyle="--", color=colour, label="validation"
        )
        axis.set_title(label)
        axis.set_xlabel("epoch")
        axis.set_ylabel("loss")
        axis.legend()
    fig.suptitle("Learning curve diagnosis: underfit, overfit, healthy")
    return save_figure(fig, Path(output_dir) / "diagnosis_demo.png")
