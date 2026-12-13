"""Lesson 7.2 lab: fill, read and normalise a confusion matrix.

Run from the module folder::

    python labs/lab_7_2_confusion_matrix/confusion_lab.py

The hand-worked example is checked in code, then the same tools run on a
five-class synthetic prediction file.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from labkit.plotting import PALETTE, save_figure, set_style

from evaltk.metrics import (
    binary_counts,
    confusion_counts,
    metric_summary,
    metrics_from_counts,
    most_confused_pairs,
    per_class_metrics,
)
from evaltk.plots import plot_confusion, save_table_csv
from evaltk.predictions import make_synthetic_predictions

MODULE_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("lab_7_2")


def _plot_two_by_two(counts: dict[str, int], path: Path) -> Path:
    """Draw the four cells of a binary confusion matrix with labels."""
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


def main(argv: list[str] | None = None) -> int:
    """Run the confusion-matrix lesson."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Confusion matrix lab.")
    parser.add_argument("--out", type=Path, default=MODULE_ROOT / "outputs" / "lab_7_2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    truth = np.asarray(["cat"] * 60 + ["dog"] * 140)
    predicted = np.asarray(["cat"] * 40 + ["dog"] * 20 + ["cat"] * 10 + ["dog"] * 130)
    counts = binary_counts(truth, predicted, "cat")
    metrics = metrics_from_counts(**counts)
    print("Hand-worked example: TP=40, FP=10, FN=20, TN=130")
    print(
        f"  accuracy {metrics['accuracy']:.3f}, precision {metrics['precision']:.3f}, "
        f"recall {metrics['recall']:.3f}, F1 {metrics['f1']:.3f}"
    )
    expected = {
        "accuracy": 0.85,
        "precision": 0.80,
        "recall": 2 / 3,
        "f1": 2 * 0.8 * (2 / 3) / (0.8 + 2 / 3),
    }
    for name, value in expected.items():
        assert abs(metrics[name] - value) < 1e-9, name
    print("  checked in code against the handbook values")

    diagram = _plot_two_by_two(counts, args.out / "two_by_two.png")
    binary_matrix = confusion_counts(truth, predicted, ["cat", "dog"])
    raw_figure = plot_confusion(
        binary_matrix, ["cat", "dog"], args.out / "confusion_raw_binary.png", title="Counts"
    )
    normalised = confusion_counts(truth, predicted, ["cat", "dog"], normalize="true")
    normal_figure = plot_confusion(
        normalised,
        ["cat", "dog"],
        args.out / "confusion_normalised_binary.png",
        title="Row-normalised",
        normalized=True,
    )
    per_class = per_class_metrics(truth, predicted, ["cat", "dog"])
    print("\nPer-class report:")
    print(per_class.round(3).to_string(index=False))
    save_table_csv(per_class, args.out / "per_class_binary.csv")

    classes = ("cat", "dog", "bird", "rabbit", "hamster")
    predictions = make_synthetic_predictions(
        n_per_class=40, classes=classes, accuracy=0.74, seed=args.seed
    )
    summary = metric_summary(predictions.y_true, predictions.y_pred, predictions.classes)
    matrix = confusion_counts(predictions.y_true, predictions.y_pred, predictions.classes)
    pairs = most_confused_pairs(predictions.y_true, predictions.y_pred, predictions.classes, top=5)
    five_raw = plot_confusion(
        matrix,
        predictions.classes,
        args.out / "confusion_raw_five.png",
        title="Five classes: counts",
    )
    five_normal = plot_confusion(
        confusion_counts(
            predictions.y_true, predictions.y_pred, predictions.classes, normalize="true"
        ),
        predictions.classes,
        args.out / "confusion_normalised_five.png",
        title="Five classes: row-normalised",
        normalized=True,
    )
    pairs_table = pd.DataFrame(pairs)
    save_table_csv(pairs_table, args.out / "most_confused_pairs.csv")
    print("\nFive-class accuracy and macro F1:")
    print(f"  accuracy {summary['accuracy']:.3f}, macro F1 {summary['macro']['f1']:.3f}")
    print("Most confused pairs (automatic):")
    print(pairs_table.round(3).to_string(index=False))

    print("\nFigures:")
    for figure in (diagram, raw_figure, normal_figure, five_raw, five_normal):
        print(f"  {figure}")
    print(
        "\nRows are actual classes. The row-normalised matrix answers: of the real cats, "
        "where did they go?"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
