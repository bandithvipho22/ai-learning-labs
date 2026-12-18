"""Figures for the evaluation toolkit.

Every function saves a PNG through ``labkit.plotting.save_figure`` and returns
the path, so callers can print it or embed it in a report.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from labkit.plotting import PALETTE, save_figure, set_style
from matplotlib.colors import to_rgb
from PIL import Image
from sklearn.metrics import auc, precision_recall_curve, roc_curve

logger = logging.getLogger(__name__)


def plot_confusion(
    matrix: np.ndarray,
    labels: list[str],
    path: str | Path,
    *,
    title: str = "Confusion matrix",
    normalized: bool = False,
) -> Path:
    """Draw a confusion matrix with counts or row shares.

    Args:
        matrix: Square count matrix; rows are actual classes.
        labels: Class names in row and column order.
        path: Output PNG path.
        title: Chart title.
        normalized: Format cells as percentages when true.

    Returns:
        The written path.
    """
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
        for column in range(values.shape[1]):
            value = values[row, column]
            text = f"{value:.2f}" if normalized else f"{int(value)}"
            ax.text(
                column,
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
    """Draw one ROC curve for two classes or one-vs-rest curves for many.

    Args:
        y_true: True class names.
        probs: Probability matrix.
        classes: Class names in column order.
        path: Output PNG path.

    Returns:
        The written path.
    """
    set_style()
    truth = np.asarray([str(value) for value in y_true])
    matrix = np.asarray(probs, dtype=float)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    if len(classes) == 2:
        positive = (truth == classes[1]).astype(int)
        fpr, tpr, _ = roc_curve(positive, matrix[:, 1])
        area = float(auc(fpr, tpr))
        ax.plot(
            fpr, tpr, color=PALETTE[0], linewidth=2, label=f"{classes[1]} vs rest (AUC {area:.3f})"
        )
    else:
        for index, name in enumerate(classes):
            positive = (truth == name).astype(int)
            fpr, tpr, _ = roc_curve(positive, matrix[:, index])
            area = float(auc(fpr, tpr))
            ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC {area:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1, label="Random (AUC 0.5)")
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
    """Draw precision against recall for a binary or multi-class model.

    Args:
        y_true: True class names.
        probs: Probability matrix.
        classes: Class names in column order.
        path: Output PNG path.

    Returns:
        The written path.
    """
    set_style()
    truth = np.asarray([str(value) for value in y_true])
    matrix = np.asarray(probs, dtype=float)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    if len(classes) == 2:
        positive = (truth == classes[1]).astype(int)
        precision, recall, _ = precision_recall_curve(positive, matrix[:, 1])
        ax.plot(recall, precision, color=PALETTE[0], linewidth=2, label=classes[1])
    else:
        for index, name in enumerate(classes):
            positive = (truth == name).astype(int)
            precision, recall, _ = precision_recall_curve(positive, matrix[:, index])
            ax.plot(recall, precision, linewidth=1.8, label=name)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")
    ax.legend(loc="lower left")
    return save_figure(fig, path)


def plot_threshold_sweep(table: pd.DataFrame, path: str | Path) -> Path:
    """Plot precision, recall and F1 as the decision threshold changes.

    Args:
        table: Output of ``evaltk.metrics.threshold_sweep``.
        path: Output PNG path.

    Returns:
        The written path.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for column, colour in zip(("precision", "recall", "f1"), PALETTE, strict=False):
        ax.plot(
            table["threshold"],
            table[column],
            marker="o",
            markersize=3,
            label=column.title(),
            color=colour,
        )
    ax.axvline(0.5, color="#666666", linestyle=":", linewidth=1, label="Default 0.5")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold sweep: the precision-recall trade-off")
    ax.legend()
    return save_figure(fig, path)


def plot_confidence_sweep(table: pd.DataFrame, path: str | Path) -> Path:
    """Plot coverage and selective accuracy as the confidence cut-off rises.

    Args:
        table: Output of ``evaltk.metrics.confidence_sweep``.
        path: Output PNG path.

    Returns:
        The written path.
    """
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
    """Draw the reliability diagram used to judge calibration.

    Args:
        bins: Output of ``evaltk.calibration.reliability_bins``.
        ece: Expected calibration error shown in the title.
        path: Output PNG path.

    Returns:
        The written path.
    """
    set_style()
    non_empty = bins.loc[bins["count"] > 0].copy()
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", label="Perfect calibration")
    if not non_empty.empty:
        centres = (non_empty["lower"] + non_empty["upper"]) / 2.0
        width = 1.0 / max(len(bins), 1) * 0.38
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


def plot_error_gallery(
    mistakes: pd.DataFrame,
    path: str | Path,
    *,
    columns: int = 4,
) -> Path:
    """Show the most confident mistakes as thumbnails.

    Missing files are allowed: the tile becomes a coloured placeholder so the
    gallery still works with synthetic prediction tables.

    Args:
        mistakes: Output of ``evaltk.errors.confident_mistakes``.
        path: Output PNG path.
        columns: Number of gallery columns. Must be positive.

    Returns:
        The written path.

    Raises:
        ValueError: If ``columns`` is not positive.
    """
    if columns < 1:
        raise ValueError("columns must be positive")
    set_style()
    rows = max(1, int(np.ceil(len(mistakes) / columns))) if len(mistakes) else 1
    fig, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 3.3 * rows), squeeze=False)
    axes_flat = axes.ravel()
    for axis in axes_flat:
        axis.axis("off")
    for position, (_, row) in enumerate(mistakes.iterrows()):
        if position >= len(axes_flat):
            break
        axis = axes_flat[position]
        try:
            with Image.open(str(row["file"])) as image:
                picture = np.asarray(image.convert("RGB"))
            axis.imshow(picture)
        except (OSError, ValueError):
            colour = PALETTE[position % len(PALETTE)]
            axis.imshow(np.full((24, 24, 3), to_rgb(colour)))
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
    """Bar chart of human error tags.

    Args:
        summary: Output of ``evaltk.errors.summarise_tags`` with ``tag`` and
            ``count`` columns.
        path: Output PNG path.

    Returns:
        The written path.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bars = ax.barh(summary["tag"], summary["count"], color=PALETTE[: len(summary)])
    ax.bar_label(bars, padding=2)
    ax.set_xlabel("Number of mistakes")
    ax.set_title("Error patterns after review")
    ax.margins(x=0.15)
    return save_figure(fig, path)


def plot_model_comparison(table: pd.DataFrame, path: str | Path) -> Path:
    """Horizontal accuracy bars with 95 percent intervals.

    Args:
        table: Output of ``evaltk.compare.comparison_table``.
        path: Output PNG path.

    Returns:
        The written path.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(7.4, 0.9 * len(table) + 2.0))
    positions = np.arange(len(table))
    values = table["accuracy"].to_numpy(dtype=float)
    lower = values - table["accuracy_lo"].to_numpy(dtype=float)
    upper = table["accuracy_hi"].to_numpy(dtype=float) - values
    ax.barh(
        positions,
        values,
        color=[PALETTE[index % len(PALETTE)] for index in range(len(table))],
        height=0.55,
    )
    ax.errorbar(values, positions, xerr=[lower, upper], fmt="none", ecolor="#333333", capsize=4)
    ax.set_yticks(positions, table["model"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.14)
    ax.set_xlabel("Accuracy (95% bootstrap interval)")
    ax.set_title("Model comparison on the same test set")
    for position, value in zip(positions, values, strict=True):
        ax.text(1.02, position, f"{value:.3f}", va="center", fontsize=9)
    ax.margins(y=0.2)
    return save_figure(fig, path)


def plot_class_metrics(per_class: pd.DataFrame, path: str | Path) -> Path:
    """Grouped bars for per-class precision, recall and F1.

    Args:
        per_class: Output of ``evaltk.metrics.per_class_metrics``.
        path: Output PNG path.

    Returns:
        The written path.
    """
    set_style()
    positions = np.arange(len(per_class))
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for offset, column, colour in zip(
        (-width, 0.0, width), ("precision", "recall", "f1"), PALETTE[:3], strict=True
    ):
        ax.bar(
            positions + offset, per_class[column], width=width, label=column.title(), color=colour
        )
    ax.set_xticks(positions, per_class["class"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class precision, recall and F1")
    ax.legend()
    return save_figure(fig, path)


def plot_two_by_two(counts: dict[str, int], path: str | Path) -> Path:
    """Draw the four labelled cells (TP, FP, FN, TN) of a binary confusion matrix."""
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
    """Write a table with UTF-8 CSV encoding.

    Args:
        table: Table to save.
        path: Destination path.

    Returns:
        The written path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    return destination
