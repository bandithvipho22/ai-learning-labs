"""Diagnose underfitting and overfitting and test regularisation remedies.

The module has two independent demonstrations:

1. Polynomial curves: the same noisy points fitted by a line (underfit), a
   cubic (good fit) and a high-degree polynomial (overfit).
2. A tiny CNN trained on a synthetic image folder under five recipes:
   baseline, augmentation, dropout, weight decay and early stopping.

Both are CPU-friendly. ``python -m rai.cli smoke`` runs a compact version in
a few seconds.
"""

from __future__ import annotations

import csv
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_VARIANTS = ("baseline", "augmentation", "dropout", "weight_decay", "early_stopping")
POLYNOMIAL_DEGREES = {"underfit": 1, "good": 3, "overfit": 15}


def make_polynomial_data(
    n: int = 40,
    noise: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create noisy samples from a sine wave.

    Args:
        n: Number of points.
        noise: Standard deviation of Gaussian noise.
        seed: Random seed.

    Returns:
        Tuple ``(x, y, y_true)`` where ``x`` has shape ``(n, 1)``.
    """
    if n < 6:
        raise ValueError("n must be at least 6")
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    y_true = np.sin(2.0 * math.pi * x)
    y = y_true + rng.normal(0.0, noise, size=n)
    return x[:, None], y, y_true


def fit_polynomial(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_grid: np.ndarray,
    degree: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a polynomial and evaluate it on a grid.

    Args:
        x_train: Training inputs, shape ``(n,)`` or ``(n, 1)``.
        y_train: Training targets, shape ``(n,)``.
        x_grid: Points at which to evaluate the fit.
        degree: Polynomial degree.

    Returns:
        Tuple ``(grid_predictions, coefficients)``.
    """
    if degree < 0:
        raise ValueError("degree must be non-negative")
    coefficients = np.polyfit(np.ravel(x_train), np.ravel(y_train), degree)
    return np.polyval(coefficients, np.ravel(x_grid)), coefficients


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the mean squared error between two arrays."""
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    return float(np.mean((y_true - y_pred) ** 2))


def polynomial_curve_demo(out_dir: str | Path, seed: int = 0) -> dict[str, Any]:
    """Run the underfit/good/overfit polynomial demonstration.

    The split is interleaved rather than the last 20% so the high-degree model
    is judged on interpolation, not wild extrapolation.

    Args:
        out_dir: Folder for ``polynomial_curves.png`` and
            ``polynomial_metrics.json``.
        seed: Random seed.

    Returns:
        Dictionary with one result per fit and the figure path.
    """
    import matplotlib.pyplot as plt
    from labkit import save_json
    from labkit.plotting import PALETTE, save_figure, set_style

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)

    x, y, _ = make_polynomial_data(seed=seed)
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(x.shape[0])
    n_train = int(x.shape[0] * 0.7)
    train_idx = np.sort(order[:n_train])
    val_idx = np.sort(order[n_train:])
    grid = np.linspace(0.0, 1.0, 300)
    truth_grid = np.sin(2.0 * math.pi * grid)

    fits: list[dict[str, Any]] = []
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for axis, (label, degree), color in zip(
        axes, POLYNOMIAL_DEGREES.items(), PALETTE, strict=False
    ):
        grid_pred, coefficients = fit_polynomial(x[train_idx], y[train_idx], grid, degree)
        train_pred = np.polyval(coefficients, x[train_idx, 0])
        val_pred = np.polyval(coefficients, x[val_idx, 0])
        result = {
            "fit": label,
            "degree": degree,
            "train_mse": round(mean_squared_error(y[train_idx], train_pred), 4),
            "val_mse": round(mean_squared_error(y[val_idx], val_pred), 4),
            "gap": round(
                mean_squared_error(y[val_idx], val_pred)
                - mean_squared_error(y[train_idx], train_pred),
                4,
            ),
        }
        fits.append(result)

        axis.scatter(x[train_idx, 0], y[train_idx], s=22, color=PALETTE[0], label="train")
        axis.scatter(x[val_idx, 0], y[val_idx], s=22, color=PALETTE[1], label="validation")
        axis.plot(grid, truth_grid, color="0.55", linewidth=1.2, label="true curve")
        axis.plot(grid, grid_pred, color=color, linewidth=2.2, label=f"degree {degree}")
        axis.set_ylim(-2.6, 2.6)
        axis.set_title(f"{label} (degree {degree})")
        axis.set_xlabel("x")
        if axis is axes[0]:
            axis.set_ylabel("y")
            axis.legend(loc="lower left")
    fig.suptitle("Underfit, good fit and overfit on the same noisy points")
    figure_path = save_figure(fig, destination / "polynomial_curves.png")

    payload = {
        "seed": seed,
        "n_train": int(train_idx.size),
        "n_val": int(val_idx.size),
        "fits": fits,
        "figure": str(figure_path),
    }
    save_json(destination / "polynomial_metrics.json", payload)
    logger.info("Polynomial demo wrote %s", figure_path)
    return payload


def build_transforms(
    image_size: int,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    augment: bool = False,
) -> Any:
    """Build an evaluation or light-augmentation transform.

    Args:
        image_size: Output square size in pixels.
        mean: Per-channel mean used for normalisation.
        std: Per-channel standard deviation used for normalisation.
        augment: Add a crop, flip and colour jitter when true.

    Returns:
        A ``torchvision.transforms.v2.Compose`` object.
    """
    import torch
    from torchvision.transforms import v2

    steps: list[Any] = [v2.ToImage()]
    if augment:
        steps.extend(
            [
                v2.RandomResizedCrop(image_size, scale=(0.7, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ]
        )
    else:
        steps.append(v2.Resize((image_size, image_size), antialias=True))
    steps.extend(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return v2.Compose(steps)


def _tiny_cnn(num_classes: int, dropout: float = 0.0) -> Any:
    """Return the tiny CNN used by the regularisation experiment."""
    import torch.nn as nn

    class TinyCNN(nn.Module):
        """Three convolution blocks followed by a linear classifier."""

        def __init__(self, classes: int, drop: float) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 48, 3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(drop),
                nn.Linear(48, classes),
            )

        def forward(self, images: Any) -> Any:
            return self.classifier(self.features(images))

    return TinyCNN(num_classes, dropout)


def _run_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any | None,
    device: Any,
    scaler: Any | None,
    precision: Any | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return loss and accuracy.

    ``precision`` is a :class:`labkit.Precision`; when omitted it is resolved
    from the device (BF16 on Ada/Ampere GPUs, FP16 elsewhere, FP32 on CPU).
    """
    import torch
    from labkit import resolve_precision

    precision = precision or resolve_precision("auto", device)
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += float(loss.detach()) * labels.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum())
            total_items += labels.size(0)
    if total_items == 0:
        return float("nan"), float("nan")
    return total_loss / total_items, total_correct / total_items


def ensure_synthetic_dataset(
    root: str | Path,
    per_class: int = 40,
    size: int = 64,
    seed: int = 42,
) -> Path:
    """Create a train/val/test synthetic ImageFolder when it is missing."""
    from labkit import make_synthetic_imagefolder

    destination = Path(root)
    if (destination / "train").is_dir():
        return destination
    make_synthetic_imagefolder(
        destination,
        classes=("cat", "dog"),
        per_class=per_class,
        size=size,
        seed=seed,
    )
    return destination


def run_variant(
    data_root: str | Path,
    variant: str,
    epochs: int = 4,
    image_size: int = 64,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
) -> dict[str, Any]:
    """Train one regularisation variant and return its history.

    Args:
        data_root: ImageFolder root with ``train`` and ``val`` folders.
        variant: One of ``baseline``, ``augmentation``, ``dropout``,
            ``weight_decay`` or ``early_stopping``.
        epochs: Maximum number of epochs.
        image_size: Input image side length.
        batch_size: Batch size.
        learning_rate: AdamW learning rate.
        seed: Random seed.
        device: Optional device override such as ``"cpu"``.

    Returns:
        Dictionary with the variant name, per-epoch history, final metrics and
        the number of epochs actually run.
    """
    import torch
    from labkit import get_device, set_seed
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    if variant not in DEFAULT_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {DEFAULT_VARIANTS}")
    if epochs < 1:
        raise ValueError("epochs must be at least 1")

    root = Path(data_root)
    if not (root / "train").is_dir():
        raise FileNotFoundError(f"missing training folder under {root}")
    set_seed(seed)
    chosen_device = get_device(device)

    train_transform = build_transforms(image_size, augment=variant == "augmentation")
    eval_transform = build_transforms(image_size)
    train_dataset = ImageFolder(root / "train", transform=train_transform)
    val_dataset = ImageFolder(root / "val", transform=eval_transform)
    if not train_dataset.classes:
        raise ValueError("training folder has no class sub-folders")

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = _tiny_cnn(len(train_dataset.classes), dropout=0.5 if variant == "dropout" else 0.0)
    model.to(chosen_device)
    criterion = torch.nn.CrossEntropyLoss()
    weight_decay = 1e-2 if variant == "weight_decay" else 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    from labkit import resolve_precision

    scaler = resolve_precision("auto", chosen_device).grad_scaler()

    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_val_accuracy = -1.0
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model, train_loader, criterion, optimizer, chosen_device, scaler
        )
        val_loss, val_accuracy = _run_epoch(
            model, val_loader, criterion, None, chosen_device, scaler
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_accuracy, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_accuracy, 4),
            }
        )
        logger.info(
            "%s epoch %d: train loss %.3f acc %.3f | val loss %.3f acc %.3f",
            variant,
            epoch,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if variant == "early_stopping" and stale_epochs >= 1:
                logger.info("%s stopped early after epoch %d", variant, epoch)
                break

    model.load_state_dict(best_state)
    final_train_loss, final_train_accuracy = _run_epoch(
        model, train_loader, criterion, None, chosen_device, scaler
    )
    final_val_loss, final_val_accuracy = _run_epoch(
        model, val_loader, criterion, None, chosen_device, scaler
    )
    return {
        "variant": variant,
        "classes": list(train_dataset.classes),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "history": history,
        "train_loss": round(final_train_loss, 4),
        "train_accuracy": round(final_train_accuracy, 4),
        "val_loss": round(final_val_loss, 4),
        "val_accuracy": round(final_val_accuracy, 4),
        "gap": round(final_train_accuracy - final_val_accuracy, 4),
    }


def plot_history(results: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Plot train/validation loss and validation accuracy for each variant."""
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for result, color in zip(results, PALETTE, strict=False):
        history = result["history"]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(
            epochs,
            [row["train_loss"] for row in history],
            color=color,
            linestyle="--",
            marker="o",
            markersize=3,
        )
        axes[0].plot(
            epochs,
            [row["val_loss"] for row in history],
            color=color,
            marker="o",
            markersize=3,
            label=result["variant"],
        )
        axes[1].plot(
            epochs,
            [row["val_accuracy"] for row in history],
            color=color,
            marker="o",
            markersize=3,
            label=result["variant"],
        )
    axes[0].set_title("Loss (dashed = train, solid = validation)")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy loss")
    axes[1].set_title("Validation accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[0].legend()
    fig.suptitle("Regularisation ablation on a tiny synthetic dataset")
    return save_figure(fig, path)


def run_ablation(
    data_root: str | Path,
    out_dir: str | Path,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    epochs: int = 4,
    image_size: int = 64,
    batch_size: int = 16,
    seed: int = 42,
    device: str | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full regularisation ablation and write tables and a figure.

    Args:
        data_root: ImageFolder root with train/val folders.
        out_dir: Destination for ``regularisation_gap.csv``,
            ``regularisation_curves.png`` and ``run_summary.json``.
        variants: Variant names to run.
        epochs: Epochs per variant.
        image_size: Input image side length.
        batch_size: Batch size.
        seed: Random seed.
        device: Optional device override.
        config: Configuration recorded in the run summary.

    Returns:
        Dictionary with ``results`` and written ``paths``.
    """
    from labkit import describe_hardware, get_device, peak_memory_gb, write_run_summary

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for variant in variants:
        results.append(
            run_variant(
                data_root,
                variant,
                epochs=epochs,
                image_size=image_size,
                batch_size=batch_size,
                seed=seed,
                device=device,
            )
        )

    table_path = destination / "regularisation_gap.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "variant",
                "epochs_run",
                "best_epoch",
                "train_accuracy",
                "val_accuracy",
                "gap",
                "val_loss",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "variant": result["variant"],
                    "epochs_run": result["epochs_run"],
                    "best_epoch": result["best_epoch"],
                    "train_accuracy": result["train_accuracy"],
                    "val_accuracy": result["val_accuracy"],
                    "gap": result["gap"],
                    "val_loss": result["val_loss"],
                }
            )

    curve_path = plot_history(results, destination / "regularisation_curves.png")
    hardware = describe_hardware()
    summary_path = write_run_summary(
        destination,
        device=str(get_device(device)),
        gpu_name=hardware.get("gpu_name"),
        peak_memory_gb=peak_memory_gb(),
        batch_size=batch_size,
        image_size=image_size,
        epochs=epochs,
        seconds=round(time.perf_counter() - started, 2),
        metrics={
            "best_val_accuracy": max(result["val_accuracy"] for result in results),
            "variants": {result["variant"]: result["val_accuracy"] for result in results},
        },
        config=config or {},
        extra={"experiment": "regularisation_ablation", "results": results},
    )
    logger.info("Ablation table written to %s", table_path)
    return {
        "results": results,
        "paths": {
            "table": str(table_path),
            "curves": str(curve_path),
            "run_summary": str(summary_path),
        },
    }
