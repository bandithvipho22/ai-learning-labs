"""Classification metrics, confusion matrices, and threshold sweeps."""

from __future__ import annotations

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


def _class_list(y_true: Sequence[Any], classes: Sequence[str] | None) -> list[str]:
    names = [str(n) for n in classes] if classes is not None else sorted({str(v) for v in y_true})
    if len(names) < 2:
        raise ValueError("at least two classes are required")
    if not {str(v) for v in y_true} <= set(names):
        raise ValueError("y_true contains labels that are not in classes")
    return names


def per_class_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    classes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Return precision, recall, F1, and support per class."""
    truth = np.asarray([str(v) for v in y_true])
    predicted = np.asarray([str(v) for v in y_pred])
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
    """Compute overall accuracy, macro, weighted, micro averages, and per class table."""
    truth = np.asarray([str(v) for v in y_true])
    predicted = np.asarray([str(v) for v in y_pred])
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
        result[average] = {"precision": float(precision), "recall": float(recall), "f1": float(f1)}
    return result


def confusion_counts(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    classes: Sequence[str] | None = None,
    normalize: str | None = None,
) -> np.ndarray:
    """Return raw count or row normalized confusion matrix."""
    truth = [str(v) for v in y_true]
    predicted = [str(v) for v in y_pred]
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
    """Return top off diagonal confusion pairs sorted by count."""
    if top < 1:
        raise ValueError("top must be positive")
    names = _class_list([str(v) for v in y_true], classes)
    matrix = confusion_counts(y_true, y_pred, names)
    totals = matrix.sum(axis=1)
    candidates = []
    for row, actual in enumerate(names):
        for col, predicted in enumerate(names):
            count = int(matrix[row, col])
            if row != col and count:
                candidates.append(
                    {
                        "actual": actual,
                        "predicted": predicted,
                        "count": count,
                        "share_of_actual": float(count / totals[row]) if totals[row] else 0.0,
                    }
                )
    candidates.sort(key=lambda item: (-item["count"], item["actual"], item["predicted"]))
    return candidates[:top]


def binary_counts(
    y_true: Sequence[Any], y_pred: Sequence[Any], positive_label: str
) -> dict[str, int]:
    """Return TP, FP, FN, and TN counts for a chosen positive class."""
    truth = np.asarray([str(v) for v in y_true])
    predicted = np.asarray([str(v) for v in y_pred])
    if truth.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same length")
    pos = str(positive_label)
    return {
        "tp": int(np.count_nonzero((truth == pos) & (predicted == pos))),
        "fp": int(np.count_nonzero((truth != pos) & (predicted == pos))),
        "fn": int(np.count_nonzero((truth == pos) & (predicted != pos))),
        "tn": int(np.count_nonzero((truth != pos) & (predicted != pos))),
    }


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 from binary counts."""
    if min(tp, fp, fn, tn) < 0:
        raise ValueError("counts must be non-negative")
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float((tp + tn) / total if total else 0.0),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def majority_baseline(
    y_true: Sequence[Any],
    y_pred: Sequence[Any] | None = None,
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a baseline predicting only the most frequent true class."""
    del y_pred
    truth = pd.Series([str(v) for v in y_true])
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
        "counts": {str(k): int(v) for k, v in counts.items()},
        "predicted": baseline,
    }


def threshold_sweep(
    y_true_binary: Sequence[Any],
    positive_probability: Sequence[float],
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute binary metrics across a range of positive probability thresholds."""
    truth = np.asarray(list(y_true_binary)).astype(int)
    probs = np.asarray(list(positive_probability), dtype=float)
    if truth.shape != probs.shape:
        raise ValueError("labels and probabilities must have the same length")
    if not set(np.unique(truth)) <= {0, 1}:
        raise ValueError("y_true_binary must contain only 0 and 1")
    cuts = [float(v) for v in (thresholds or np.arange(0.05, 1.0, 0.05))]
    rows = []
    for threshold in cuts:
        pred = (probs >= threshold).astype(int)
        tp = int(np.count_nonzero((truth == 1) & (pred == 1)))
        fp = int(np.count_nonzero((truth == 0) & (pred == 1)))
        fn = int(np.count_nonzero((truth == 1) & (pred == 0)))
        tn = int(np.count_nonzero((truth == 0) & (pred == 0)))
        metrics = metrics_from_counts(tp, fp, fn, tn)
        rows.append(
            {
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "predicted_positive": int(np.count_nonzero(pred)),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def confidence_sweep(
    confidence: Sequence[float],
    correct: Sequence[int],
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Compute coverage and selective accuracy across confidence cutoffs."""
    scores = np.asarray(list(confidence), dtype=float)
    flags = np.asarray(list(correct), dtype=float)
    if scores.shape != flags.shape:
        raise ValueError("confidence and correct must have the same length")
    cuts = [float(v) for v in (thresholds or (0.0, *np.arange(0.5, 1.0, 0.05)))]
    total = scores.size
    rows = []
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
    """Compute macro ROC AUC and average precision from class probabilities."""
    names = [str(n) for n in classes]
    truth = np.asarray([str(v) for v in y_true])
    matrix = np.asarray(probs, dtype=float)
    if matrix.shape != (truth.size, len(names)):
        raise ValueError("probs shape does not match y_true and classes")
    missing = set(names) - set(truth)
    if missing:
        raise ValueError(f"classes missing from y_true: {sorted(missing)}")

    if len(names) == 2:
        binary = (truth == names[1]).astype(int)
        return {
            "roc_auc": float(roc_auc_score(binary, matrix[:, 1])),
            "average_precision": float(average_precision_score(binary, matrix[:, 1])),
            "per_class": {
                names[0]: float(roc_auc_score((truth == names[0]).astype(int), matrix[:, 0])),
                names[1]: float(roc_auc_score(binary, matrix[:, 1])),
            },
        }

    binary_matrix = label_binarize(truth, classes=names)
    per_class = {}
    for index, name in enumerate(names):
        column = binary_matrix[:, index]
        if column.min() == column.max():
            raise ValueError(f"class {name!r} is not present in both labels")
        per_class[name] = float(roc_auc_score(column, matrix[:, index]))
    avg_prec = [
        average_precision_score(binary_matrix[:, i], matrix[:, i]) for i in range(len(names))
    ]
    return {
        "roc_auc": float(np.mean(list(per_class.values()))),
        "average_precision": float(np.mean(avg_prec)),
        "per_class": per_class,
    }
