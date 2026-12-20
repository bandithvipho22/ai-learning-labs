"""Calibration metrics and reliability binning for classification probabilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from evaltk.predictions import PredictionSet


def _confidence_and_correct(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(probs, dtype=float)
    truth = np.asarray([str(value) for value in y_true])
    indices = np.argmax(matrix, axis=1)
    predicted = np.asarray([classes[int(index)] for index in indices])
    confidence = matrix[np.arange(len(truth)), indices]
    return confidence, (truth == predicted).astype(int)


def reliability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Group predictions into equal width confidence bins and compute calibration gaps."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    confidence, correct = _confidence_and_correct(y_true, probs, classes)
    clipped = np.clip(confidence, 0.0, 1.0)
    bin_index = np.minimum((clipped * n_bins).astype(int), n_bins - 1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(confidence)
    rows = []
    for index in range(n_bins):
        mask = bin_index == index
        count = int(np.count_nonzero(mask))
        avg_conf = float(clipped[mask].mean()) if count else float("nan")
        accuracy = float(correct[mask].mean()) if count else float("nan")
        rows.append(
            {
                "bin": index + 1,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "share": count / total if total else 0.0,
                "confidence": avg_conf,
                "accuracy": accuracy,
                "gap": (accuracy - avg_conf) if count else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> float:
    """Return weighted average absolute calibration gap across confidence bins."""
    table = reliability_bins(y_true, probs, classes, n_bins=n_bins)
    if table["count"].sum() == 0:
        raise ValueError("no predictions to calibrate")
    weighted = table["share"] * table["gap"].abs().fillna(0.0)
    return float(weighted.sum())


def maximum_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> float:
    """Return the largest absolute calibration gap among non empty bins."""
    table = reliability_bins(y_true, probs, classes, n_bins=n_bins)
    non_empty = table.loc[table["count"] > 0, "gap"].abs()
    return float(non_empty.max()) if not non_empty.empty else 0.0


def brier_score(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> float:
    """Return mean squared error between predicted probabilities and one hot truth."""
    mapping = {name: index for index, name in enumerate(classes)}
    truth = np.asarray([str(value) for value in y_true])
    unknown = set(truth) - set(mapping)
    if unknown:
        raise ValueError(f"labels not in classes: {sorted(unknown)}")
    matrix = np.asarray(probs, dtype=float)
    one_hot = np.zeros_like(matrix)
    one_hot[np.arange(len(truth)), [mapping[name] for name in truth]] = 1.0
    return float(np.mean(np.sum((matrix - one_hot) ** 2, axis=1)))


def calibration_summary(
    predictions: PredictionSet,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, MCE, Brier score, and confidence bin table for predictions."""
    table = reliability_bins(
        predictions.y_true, predictions.probs, predictions.classes, n_bins=n_bins
    )
    weighted = table["share"] * table["gap"].abs().fillna(0.0)
    non_empty = table.loc[table["count"] > 0, "gap"].abs()
    return {
        "ece": float(weighted.sum()) if table["count"].sum() else 0.0,
        "mce": float(non_empty.max()) if not non_empty.empty else 0.0,
        "brier": brier_score(predictions.y_true, predictions.probs, predictions.classes),
        "bins": table,
        "n_bins": n_bins,
    }
