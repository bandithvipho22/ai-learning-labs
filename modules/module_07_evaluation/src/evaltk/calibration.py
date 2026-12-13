"""Calibration: does a stated probability match the observed hit rate?

A classifier that says 0.90 should be right about 90 percent of the time among
all the rows where it says 0.90. The reliability diagram shows the gap and the
Expected Calibration Error (ECE) squeezes it into one number.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from evaltk.predictions import PredictionSet

logger = logging.getLogger(__name__)


def _confidence_and_correct(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted-class confidence and correctness flags."""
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
    """Group predictions by confidence and compare confidence with accuracy.

    The bins are equal width on the confidence scale. Empty bins are kept in
    the table with zero counts so the diagram has a stable x-axis.

    Args:
        y_true: True class names.
        probs: Probability matrix.
        classes: Class names in column order.
        n_bins: Number of equal-width buckets. Must be positive.

    Returns:
        DataFrame with bin bounds, count, share, mean confidence, accuracy and
        the signed gap ``accuracy - confidence``.

    Raises:
        ValueError: If ``n_bins`` is not positive or the inputs are inconsistent.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    confidence, correct = _confidence_and_correct(y_true, probs, classes)
    clipped = np.clip(confidence, 0.0, 1.0)
    bin_index = np.minimum((clipped * n_bins).astype(int), n_bins - 1)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    total = len(confidence)
    for index in range(n_bins):
        mask = bin_index == index
        count = int(np.count_nonzero(mask))
        average_confidence = float(clipped[mask].mean()) if count else float("nan")
        accuracy = float(correct[mask].mean()) if count else float("nan")
        rows.append(
            {
                "bin": index + 1,
                "lower": float(edges[index]),
                "upper": float(edges[index + 1]),
                "count": count,
                "share": count / total if total else 0.0,
                "confidence": average_confidence,
                "accuracy": accuracy,
                "gap": (accuracy - average_confidence) if count else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> float:
    """Return the weighted mean absolute confidence gap.

    Args:
        y_true: True class names.
        probs: Probability matrix.
        classes: Class names in column order.
        n_bins: Number of confidence buckets.

    Returns:
        ECE between 0 and 1. Zero is perfect calibration.

    Raises:
        ValueError: If there are no rows.
    """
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
    """Return the largest absolute gap among non-empty confidence bins.

    Args:
        y_true: True class names.
        probs: Probability matrix.
        classes: Class names in column order.
        n_bins: Number of confidence buckets.

    Returns:
        Maximum calibration gap between 0 and 1.
    """
    table = reliability_bins(y_true, probs, classes, n_bins=n_bins)
    non_empty = table.loc[table["count"] > 0, "gap"].abs()
    return float(non_empty.max()) if not non_empty.empty else 0.0


def brier_score(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
) -> float:
    """Return the mean squared distance between probabilities and one-hot truth.

    Args:
        y_true: True class names.
        probs: Probability matrix.
        classes: Class names in column order.

    Returns:
        Brier score between 0 and 2 for valid probability rows. Lower is better.

    Raises:
        ValueError: If a true label is not in ``classes``.
    """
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
    """Compute ECE, maximum calibration error and Brier score for a model.

    Args:
        predictions: Prediction set to score.
        n_bins: Number of confidence buckets.

    Returns:
        Dictionary with the three calibration numbers, the bin table and the
        bucket count.
    """
    table = reliability_bins(
        predictions.y_true, predictions.probs, predictions.classes, n_bins=n_bins
    )
    return {
        "ece": expected_calibration_error(
            predictions.y_true, predictions.probs, predictions.classes, n_bins=n_bins
        ),
        "mce": maximum_calibration_error(
            predictions.y_true, predictions.probs, predictions.classes, n_bins=n_bins
        ),
        "brier": brier_score(predictions.y_true, predictions.probs, predictions.classes),
        "bins": table,
        "n_bins": n_bins,
    }
