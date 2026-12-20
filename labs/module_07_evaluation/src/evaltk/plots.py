"""Matplotlib figure helpers for Module 7 evaluation reports and labs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from labkit.plotting import PALETTE, save_figure, set_style
from matplotlib.colors import to_rgb
from PIL import Image
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def plot_confusion(
    matrix: np.ndarray,
    labels: list[str],
    path: str | Path,
    *,
    title: str = "Confusion matrix",
    normalized: bool = False,
) -> Path:
    """Plot a confusion matrix heatmap with integer counts or normalized shares."""
    set_style()
    values = np.asarray(matrix, dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(values, cmap="Blues")
    fig.colorbar(image, ax=ax, shrink=0.85)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)
    threshold = values.max() * 0.55 if values.size else 0.0
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            text = f"{value:.2f}" if normalized else f"{int(value)}"
            ax.text(
                col,
                row,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "#1a1a1a",
                fontsize=9,
            )
    return save_figure(fig, path)


def plot_roc_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    path: str | Path,
) -> Path:
    """Plot binary or one versus rest ROC curves."""
    set_style()
    truth = np.asarray([str(v) for v in y_true])
    matrix = np.asarray(probs, dtype=float)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve((truth == classes[1]).astype(int), matrix[:, 1])
        ax.plot(
            fpr,
            tpr,
            color=PALETTE[0],
            lw=2,
            label=f"{classes[1]} vs rest (AUC {auc(fpr, tpr):.3f})",
        )
    else:
        for index, name in enumerate(classes):
            fpr, tpr, _ = roc_curve((truth == name).astype(int), matrix[:, index])
            ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1, label="Random (AUC 0.5)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    return save_figure(fig, path)


def plot_pr_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    path: str | Path,
) -> Path:
    """Plot precision versus recall curves for binary or multi class outputs."""
    set_style()
    truth = np.asarray([str(v) for v in y_true])
    matrix = np.asarray(probs, dtype=float)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    if len(classes) == 2:
        precision, recall, _ = precision_recall_curve(
            (truth == classes[1]).astype(int), matrix[:, 1]
        )
        ax.plot(recall, precision, color=PALETTE[0], lw=2, label=classes[1])
    else:
        for index, name in enumerate(classes):
            precision, recall, _ = precision_recall_curve(
                (truth == name).astype(int), matrix[:, index]
            )
            ax.plot(recall, precision, lw=1.8, label=name)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")
    ax.legend(loc="lower left")
    return save_figure(fig, path)


def plot_threshold_sweep(table: pd.DataFrame, path: str | Path) -> Path:
    """Plot precision, recall, and F1 across decision probability thresholds."""
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for col, colour in zip(("precision", "recall", "f1"), PALETTE, strict=False):
        ax.plot(
            table["threshold"],
            table[col],
            marker="o",
            markersize=3,
            label=col.title(),
            color=colour,
        )
    ax.axvline(0.5, color="#666666", linestyle=":", lw=1, label="Default 0.5")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold sweep: the precision-recall trade-off")
    ax.legend()
    return save_figure(fig, path)


def plot_confidence_sweep(table: pd.DataFrame, path: str | Path) -> Path:
    """Plot sample coverage and selective accuracy across confidence thresholds."""
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(table["threshold"], table["coverage"], marker="o", color=PALETTE[0], label="Coverage")
    ax.plot(
        table["threshold"],
        table["accuracy"],
        marker="s",
        color=PALETTE[1],
        label="Accuracy on answered rows",
    )
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Minimum confidence")
    ax.set_ylabel("Score")
    ax.set_title("Confidence sweep: answer less, be more accurate")
    ax.legend()
    return save_figure(fig, path)


def plot_reliability(bins: pd.DataFrame, ece: float, path: str | Path) -> Path:
    """Plot a confidence reliability bar diagram against the calibration diagonal."""
    set_style()
    non_empty = bins.loc[bins["count"] > 0].copy()
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", label="Perfect calibration")
    if not non_empty.empty:
        centres = (non_empty["lower"] + non_empty["upper"]) / 2.0
        width = 0.38 / max(len(bins), 1)
        ax.bar(
            centres,
            non_empty["accuracy"],
            width=width,
            color=PALETTE[0],
            alpha=0.8,
            label="Observed accuracy",
        )
        ax.bar(
            centres + width,
            non_empty["confidence"],
            width=width,
            color=PALETTE[1],
            alpha=0.55,
            label="Stated confidence",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Reliability diagram (ECE {ece:.3f})")
    ax.legend(loc="upper left")
    return save_figure(fig, path)


def plot_error_gallery(mistakes: pd.DataFrame, path: str | Path, *, columns: int = 4) -> Path:
    """Render a grid of highest confidence mistake thumbnails with placeholders."""
    if columns < 1:
        raise ValueError("columns must be positive")
    set_style()
    rows = max(1, int(np.ceil(len(mistakes) / columns))) if len(mistakes) else 1
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.3 * rows), squeeze=False)
    axes_flat = axes.ravel()
    for axis in axes_flat:
        axis.axis("off")
    for pos, (_, row) in enumerate(mistakes.iterrows()):
        if pos >= len(axes_flat):
            break
        axis = axes_flat[pos]
        try:
            with Image.open(str(row["file"])) as image:
                axis.imshow(np.asarray(image.convert("RGB")))
        except (OSError, ValueError):
            axis.imshow(np.full((24, 24, 3), to_rgb(PALETTE[pos % len(PALETTE)])))
            axis.text(
                0.5,
                0.5,
                "image not on disk\n(synthetic run)",
                ha="center",
                va="center",
                fontsize=8,
                color="#222222",
                transform=axis.transAxes,
            )
        axis.set_title(
            f"true {row['true']} / pred {row['predicted']}\n"
            f"confidence {row['confidence']:.2f}\n{Path(str(row['file'])).name}",
            fontsize=8,
        )
    fig.suptitle("Most confident mistakes: read these first", fontsize=12, fontweight="bold")
    return save_figure(fig, path)


def plot_tag_summary(summary: pd.DataFrame, path: str | Path) -> Path:
    """Plot horizontal bar chart of mistake review tag counts."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.barh(summary["tag"], summary["count"], color=PALETTE[: len(summary)])
    ax.bar_label(bars, padding=2)
    ax.set_xlabel("Number of mistakes")
    ax.set_title("Error patterns after review")
    ax.margins(x=0.15)
    return save_figure(fig, path)


def plot_model_comparison(table: pd.DataFrame, path: str | Path) -> Path:
    """Plot horizontal accuracy bars with bootstrap confidence intervals."""
    set_style()
    fig, ax = plt.subplots(figsize=(7.4, 0.9 * len(table) + 2.0))
    positions = np.arange(len(table))
    values = table["accuracy"].to_numpy(dtype=float)
    lower = values - table["accuracy_lo"].to_numpy(dtype=float)
    upper = table["accuracy_hi"].to_numpy(dtype=float) - values
    ax.barh(
        positions,
        values,
        color=[PALETTE[i % len(PALETTE)] for i in range(len(table))],
        height=0.55,
    )
    ax.errorbar(values, positions, xerr=[lower, upper], fmt="none", ecolor="#333333", capsize=4)
    ax.set_yticks(positions, table["model"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("Accuracy (95% bootstrap interval)")
    ax.set_title("Model comparison on the same test set")
    for pos, value in zip(positions, values, strict=True):
        ax.text(1.02, pos, f"{value:.3f}", va="center", fontsize=9)
    ax.margins(y=0.2)
    return save_figure(fig, path)


def plot_class_metrics(per_class: pd.DataFrame, path: str | Path) -> Path:
    """Plot grouped bars for per class precision, recall, and F1."""
    set_style()
    positions = np.arange(len(per_class))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for offset, col, colour in zip(
        (-width, 0.0, width), ("precision", "recall", "f1"), PALETTE[:3], strict=True
    ):
        ax.bar(positions + offset, per_class[col], width=width, label=col.title(), color=colour)
    ax.set_xticks(positions, per_class["class"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class precision, recall and F1")
    ax.legend()
    return save_figure(fig, path)


def plot_two_by_two(counts: dict[str, int], path: str | Path) -> Path:
    """Draw labeled TP, FP, FN, and TN quadrants for a binary confusion matrix."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    cells = [
        (0, 1, "True positive", counts["tp"], PALETTE[0]),
        (1, 1, "False positive", counts["fp"], PALETTE[1]),
        (0, 0, "False negative", counts["fn"], PALETTE[4]),
        (1, 0, "True negative", counts["tn"], PALETTE[3]),
    ]
    for x, y, label, value, colour in cells:
        ax.add_patch(
            plt.Rectangle((x, y), 1, 1, facecolor=colour, alpha=0.18, edgecolor=colour, linewidth=2)
        )
        ax.text(x + 0.5, y + 0.62, label, ha="center", va="center", fontsize=11, fontweight="bold")
        ax.text(x + 0.5, y + 0.32, str(value), ha="center", va="center", fontsize=20)
    ax.text(1.0, 2.06, "Predicted positive", ha="center", fontsize=10)
    ax.text(1.0, -0.12, "Predicted negative", ha="center", fontsize=10)
    ax.text(-0.06, 1.5, "Actual\npositive", ha="right", va="center", fontsize=10)
    ax.text(-0.06, 0.5, "Actual\nnegative", ha="right", va="center", fontsize=10)
    ax.set_title("The four cells: TP, FP, FN, TN", pad=24)
    return save_figure(fig, path)


def save_table_csv(table: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to CSV using UTF8 encoding."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    return destination
