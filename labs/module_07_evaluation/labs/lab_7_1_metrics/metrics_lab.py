"""Lesson 7.1 lab: choose metrics by the cost of each mistake.

Run from the module folder::

    python labs/lab_7_1_metrics/metrics_lab.py

The lab uses a synthetic two-class prediction file so it works offline. Pass
``--pred outputs/resnet18/predictions.npz`` to use a real model.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaltk.calibration import calibration_summary
from evaltk.metrics import (
    majority_baseline,
    metric_summary,
    ranking_metrics,
    threshold_sweep,
)
from evaltk.plots import (
    plot_class_metrics,
    plot_pr_curve,
    plot_reliability,
    plot_roc_curve,
    plot_threshold_sweep,
    save_table_csv,
)
from evaltk.predictions import (
    load_predictions,
    make_synthetic_predictions,
    save_predictions,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("lab_7_1")


def _imbalanced_demo() -> pd.DataFrame:
    """Show why 98 percent accuracy can still be useless."""
    truth = np.asarray(["fraud"] * 20 + ["normal"] * 980)
    predicted = np.asarray(["normal"] * 1000)
    summary = metric_summary(truth, predicted, ["fraud", "normal"])
    return pd.DataFrame(
        [
            {
                "model": "always normal",
                "accuracy": summary["accuracy"],
                "fraud_precision": summary["per_class"].iloc[0]["precision"],
                "fraud_recall": summary["per_class"].iloc[0]["recall"],
                "macro_f1": summary["macro"]["f1"],
            }
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """Run the metric, ROC, PR, threshold and calibration tour."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Classification metrics lab.")
    parser.add_argument("--pred", type=Path, help="Optional two-class predictions.npz.")
    parser.add_argument("--out", type=Path, default=MODULE_ROOT / "outputs" / "lab_7_1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.pred is not None:
        predictions = load_predictions(args.pred)
        if len(predictions.classes) != 2:
            logger.error("Lab 7.1 needs a two-class prediction file.")
            return 2
    else:
        predictions = make_synthetic_predictions(
            n_per_class=150, classes=("cat", "dog"), seed=args.seed
        )
        save_predictions(
            args.out / "predictions.npz",
            y_true=predictions.y_true,
            y_pred=predictions.y_pred,
            probs=predictions.probs,
            classes=predictions.classes,
            files=predictions.files,
            meta=predictions.meta,
        )

    print(f"Prediction file classes: {predictions.classes}; rows: {len(predictions)}")
    summary = metric_summary(predictions.y_true, predictions.y_pred, predictions.classes)
    table = pd.DataFrame(
        [
            {
                "average": "macro",
                "precision": summary["macro"]["precision"],
                "recall": summary["macro"]["recall"],
                "f1": summary["macro"]["f1"],
            },
            {
                "average": "weighted",
                "precision": summary["weighted"]["precision"],
                "recall": summary["weighted"]["recall"],
                "f1": summary["weighted"]["f1"],
            },
            {
                "average": "micro",
                "precision": summary["micro"]["precision"],
                "recall": summary["micro"]["recall"],
                "f1": summary["micro"]["f1"],
            },
        ]
    )
    table["accuracy"] = summary["accuracy"]
    print("\nAccuracy and averages:")
    print(table.round(4).to_string(index=False))
    print("\nPer class:")
    print(summary["per_class"].round(4).to_string(index=False))
    save_table_csv(table, args.out / "metric_averages.csv")
    save_table_csv(summary["per_class"], args.out / "per_class.csv")

    ranking = ranking_metrics(predictions.y_true, predictions.probs, predictions.classes)
    baseline = majority_baseline(predictions.y_true, predictions.y_pred, predictions.classes)
    print(
        f"\nROC-AUC {ranking['roc_auc']:.3f}; average precision "
        f"{ranking['average_precision']:.3f}. Majority baseline accuracy "
        f"{baseline['accuracy']:.3f} (always {baseline['class']})."
    )

    imbalanced = _imbalanced_demo()
    print("\nWhy accuracy misleads on rare events:")
    print(imbalanced.round(3).to_string(index=False))
    save_table_csv(imbalanced, args.out / "imbalanced_example.csv")

    binary_truth = (predictions.y_true == predictions.classes[1]).astype(int)
    thresholds = threshold_sweep(binary_truth, predictions.probs[:, 1])
    save_table_csv(thresholds, args.out / "threshold_sweep.csv")
    display = thresholds.iloc[1::2]
    print("\nThreshold sweep (every 0.2):")
    print(
        display[["threshold", "precision", "recall", "f1", "predicted_positive"]]
        .round(3)
        .to_string(index=False)
    )

    calibration = calibration_summary(predictions, n_bins=10)
    print(
        f"\nCalibration: ECE {calibration['ece']:.3f}, maximum gap "
        f"{calibration['mce']:.3f}, Brier {calibration['brier']:.3f}."
    )
    save_table_csv(calibration["bins"], args.out / "calibration_bins.csv")

    figures = [
        plot_class_metrics(summary["per_class"], args.out / "class_metrics.png"),
        plot_roc_curve(
            predictions.y_true, predictions.probs, predictions.classes, args.out / "roc_curve.png"
        ),
        plot_pr_curve(
            predictions.y_true, predictions.probs, predictions.classes, args.out / "pr_curve.png"
        ),
        plot_threshold_sweep(thresholds, args.out / "threshold_sweep.png"),
        plot_reliability(calibration["bins"], calibration["ece"], args.out / "reliability.png"),
    ]
    print("\nFigures:")
    for figure in figures:
        print(f"  {figure}")
    print(
        "\nRead the first threshold row and the 0.5 row. Which mistake is more expensive "
        "in your application: a miss or a false alarm?"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
