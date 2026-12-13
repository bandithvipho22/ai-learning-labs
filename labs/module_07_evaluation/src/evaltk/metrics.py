"""Classification metrics built on scikit-learn plus explicit count logic.

Accuracy is easy to misread. These helpers always keep the per-class view and
the confusion matrix next to the headline number. The hand-worked Lesson 7.2
example is reproduced by :func:`metrics_from_counts`.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)


def _class_list(y_true: Sequence[Any], classes: Sequence[str] | None) -> list[str]:
    """Return the class order, checking that every true label is known."""
    if classes is not None:
        names = [str(name) for name in classes]
    else:
        names = sorted({str(value) for value in y_true})
    if len(names) < 2:
        raise ValueError("at least two classes are required")
    if not set(str(value) for value in y_true) <= set(names):
        raise ValueError("y_true contains labels that are not in classes")
    return names


def per_class_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    classes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Precision, recall, F1 and support for every class.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        classes: Class order. Defaults to the sorted labels in ``y_true``.

    Returns:
        DataFrame with one row per class.

    Raises:
        ValueError: If the class list is invalid or lengths differ.
    """
    truth = np.asarray([str(value) for value in y_true])
    predicted = np.asarray([str(value) for value in y_pred])
    if truth.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same length")
    names = _class_list(truth, classes)
    unknown = set(predicted) - set(names)
    if unknown:
        raise ValueError(f"y_pred contains labels that are not in classes: {sorted(unknown)}")
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=names, average=None, zero_division=0
    )
    return pd.DataFrame(
        {
            "class": names,
            "precision": precision.astype(float),
            "recall": recall.astype(float),
            "f1": f1.astype(float),
            "support": support.astype(int),
        }
    )


def metric_summary(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy and macro, weighted and micro precision/recall/F1.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        classes: Class order. Defaults to the sorted labels in ``y_true``.

    Returns:
        Dictionary with ``accuracy``, three averaged metric dictionaries, the
        per-class table, the number of rows and the class list.

    Raises:
        ValueError: If the inputs are inconsistent.
    """
    truth = np.asarray([str(value) for value in y_true])
    predicted = np.asarray([str(value) for value in y_pred])
    if truth.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same length")
    names = _class_list(truth, classes)

    result: dict[str, Any] = {
        "n": int(truth.size),
        "classes": names,
        "accuracy": float(accuracy_score(truth, predicted)),
        "per_class": per_class_metrics(truth, predicted, names),
    }
    for average in ("macro", "weighted", "micro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, labels=names, average=average, zero_division=0
        )
        result[average] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    return result


def confusion_counts(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    classes: Sequence[str] | None = None,
    normalize: str | None = None,
) -> np.ndarray:
    """Return a confusion matrix, optionally row-normalised.

    Rows are actual classes and columns are predicted classes, matching
    scikit-learn.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        classes: Class order.
        normalize: ``None`` for raw counts, ``"true"`` for row shares.

    Returns:
        Square array with one row and column per class.

    Raises:
        ValueError: If ``normalize`` is unsupported.
    """
    truth = [str(value) for value in y_true]
    predicted = [str(value) for value in y_pred]
    names = _class_list(truth, classes)
    if normalize not in {None, "true"}:
        raise ValueError("normalize must be None or 'true'")
    return confusion_matrix(truth, predicted, labels=names, normalize=normalize)


def most_confused_pairs(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    classes: Sequence[str] | None = None,
    top: int = 3,
) -> list[dict[str, Any]]:
    """List the off-diagonal cells with the largest counts.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        classes: Class order.
        top: Number of pairs to return. Must be positive.

    Returns:
        List of dictionaries with actual class, predicted class, count and the
        share of that actual class that went to the wrong column.

    Raises:
        ValueError: If ``top`` is not positive.
    """
    if top < 1:
        raise ValueError("top must be positive")
    names = _class_list([str(value) for value in y_true], classes)
    matrix = confusion_counts(y_true, y_pred, names)
    totals = matrix.sum(axis=1)
    candidates = []
    for row, actual in enumerate(names):
        for column, predicted in enumerate(names):
            if row == column:
                continue
            count = int(matrix[row, column])
            if count:
                share = float(count / totals[row]) if totals[row] else 0.0
                candidates.append(
                    {
                        "actual": actual,
                        "predicted": predicted,
                        "count": count,
                        "share_of_actual": share,
                    }
                )
    candidates.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))
    return candidates[:top]


def binary_counts(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    positive_label: str,
) -> dict[str, int]:
    """Return the four cells of a two-class confusion matrix.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        positive_label: The class treated as "yes".

    Returns:
        Dictionary with ``tp``, ``fp``, ``fn`` and ``tn``.
    """
    truth = np.asarray([str(value) for value in y_true])
    predicted = np.asarray([str(value) for value in y_pred])
    if truth.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same length")
    positive = str(positive_label)
    return {
        "tp": int(np.count_nonzero((truth == positive) & (predicted == positive))),
        "fp": int(np.count_nonzero((truth != positive) & (predicted == positive))),
        "fn": int(np.count_nonzero((truth == positive) & (predicted != positive))),
        "tn": int(np.count_nonzero((truth != positive) & (predicted != positive))),
    }


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    """Compute accuracy, precision, recall and F1 from confusion counts.

    Args:
        tp: True positives.
        fp: False positives.
        fn: False negatives.
        tn: True negatives.

    Returns:
        Dictionary of four metrics. Each is ``0.0`` when its denominator is
        zero, which is the usual convention for a class that was never
        predicted or never present.

    Raises:
        ValueError: If any count is negative.
    """
    if min(tp, fp, fn, tn) < 0:
        raise ValueError("counts must be non-negative")
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def majority_baseline(
    y_true: Sequence[Any],
    y_pred: Sequence[Any] | None = None,
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Score a model that always predicts the most common class.

    Args:
        y_true: True labels.
        y_pred: Optional model predictions, kept so the signature matches the
            other scoring helpers; the baseline ignores them.
        classes: Class order for the metric tables.

    Returns:
        Dictionary with the baseline class, accuracy, macro F1 and class counts.
    """
    del y_pred
    truth = pd.Series([str(value) for value in y_true])
    if truth.empty:
        raise ValueError("y_true must not be empty")
    counts = truth.value_counts()
    baseline = str(counts.index[0])
    predicted = np.asarray([baseline] * len(truth))
    summary = metric_summary(truth.to_numpy(), predicted, classes)
    return {
        "class": baseline,
        "accuracy": summary["accuracy"],
        "macro_f1": summary["macro"]["f1"],
        "counts": {str(key): int(value) for key, value in counts.items()},
        "predicted": baseline,
    }


def threshold_sweep(
    y_true_binary: Sequence[Any],
    positive_probability: Sequence[float],
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Score every threshold for a two-class decision.

    Args:
        y_true_binary: Values in ``{0, 1}`` or booleans.
        positive_probability: Probability of the positive class.
        thresholds: Cut-offs to test. Defaults to 0.05 through 0.95 in steps of
            0.05. A row is predicted positive when its probability is at least
            the threshold.

    Returns:
        DataFrame with counts, precision, recall, F1 and the number predicted
        positive for every threshold.

    Raises:
        ValueError: If lengths differ or the labels are not binary.
    """
    truth = np.asarray(list(y_true_binary)).astype(int)
    probabilities = np.asarray(list(positive_probability), dtype=float)
    if truth.shape != probabilities.shape:
        raise ValueError("labels and probabilities must have the same length")
    if not set(np.unique(truth)) <= {0, 1}:
        raise ValueError("y_true_binary must contain only 0 and 1")
    cuts = [float(value) for value in (thresholds or np.arange(0.05, 1.0, 0.05))]
    rows = []
    for threshold in cuts:
        predicted = (probabilities >= threshold).astype(int)
        tp = int(np.count_nonzero((truth == 1) & (predicted == 1)))
        fp = int(np.count_nonzero((truth == 0) & (predicted == 1)))
        fn = int(np.count_nonzero((truth == 1) & (predicted == 0)))
        tn = int(np.count_nonzero((truth == 0) & (predicted == 0)))
        metrics = metrics_from_counts(tp, fp, fn, tn)
        rows.append(
            {
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "predicted_positive": int(np.count_nonzero(predicted)),
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "accuracy": metrics["accuracy"],
            }
        )
    return pd.DataFrame(rows)


def confidence_sweep(
    confidence: Sequence[float],
    correct: Sequence[int],
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Measure coverage and accuracy when low-confidence rows are rejected.

    A selective classifier answers only when its confidence is at least the
    threshold. The table shows how much of the test set is answered (coverage)
    and how accurate those answers are.

    Args:
        confidence: Confidence of the predicted class for every row.
        correct: 0/1 correctness flags.
        thresholds: Cut-offs to test. Defaults to 0.50 through 0.95 in steps of
            0.05 plus 0.0, which keeps every row.

    Returns:
        DataFrame with threshold, coverage, answered rows and accuracy among the
        answered rows.

    Raises:
        ValueError: If the inputs have different lengths.
    """
    scores = np.asarray(list(confidence), dtype=float)
    flags = np.asarray(list(correct), dtype=float)
    if scores.shape != flags.shape:
        raise ValueError("confidence and correct must have the same length")
    cuts = [float(value) for value in (thresholds or (0.0, *np.arange(0.5, 1.0, 0.05)))]
    rows = []
    total = scores.size
    for threshold in cuts:
        kept = scores >= threshold
        count = int(np.count_nonzero(kept))
        rows.append(
            {
                "threshold": threshold,
                "coverage": count / total if total else 0.0,
                "answered": count,
                "accuracy": float(flags[kept].mean()) if count else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def ranking_metrics(
    y_true: Sequence[Any],
    probs: np.ndarray,
    classes: Sequence[str],
) -> dict[str, Any]:
    """Compute ROC-AUC and average precision from probabilities.

    For two classes the positive class is the second class in ``classes``. For
    more classes every class is scored one against the rest and the macro mean
    is reported.

    Args:
        y_true: True class names.
        probs: Probability matrix with shape ``(n, len(classes))``.
        classes: Class names in column order.

    Returns:
        Dictionary with macro ROC-AUC, macro average precision and per-class
        AUC values.

    Raises:
        ValueError: If shapes are inconsistent or a class is missing.
    """
    names = [str(name) for name in classes]
    truth = np.asarray([str(value) for value in y_true])
    matrix = np.asarray(probs, dtype=float)
    if matrix.shape != (truth.size, len(names)):
        raise ValueError("probs shape does not match y_true and classes")
    missing = set(names) - set(truth)
    if missing:
        raise ValueError(f"classes missing from y_true: {sorted(missing)}")

    if len(names) == 2:
        binary = (truth == names[1]).astype(int)
        scores = matrix[:, 1]
        return {
            "roc_auc": float(roc_auc_score(binary, scores)),
            "average_precision": float(average_precision_score(binary, scores)),
            "per_class": {
                names[0]: float(roc_auc_score((truth == names[0]).astype(int), matrix[:, 0])),
                names[1]: float(roc_auc_score(binary, scores)),
            },
        }

    binary_matrix = label_binarize(truth, classes=names)
    per_class = {}
    for index, name in enumerate(names):
        column = binary_matrix[:, index]
        if column.min() == column.max():
            raise ValueError(f"class {name!r} is not present in both labels")
        per_class[name] = float(roc_auc_score(column, matrix[:, index]))
    return {
        "roc_auc": float(np.mean(list(per_class.values()))),
        "average_precision": float(
            np.mean(
                [
                    average_precision_score(binary_matrix[:, index], matrix[:, index])
                    for index in range(len(names))
                ]
            )
        ),
        "per_class": per_class,
    }
