"""Confidence intervals and fair model comparison.

Two models may differ by a couple of percentage points on a small test set. A
bootstrap interval and a paired test say whether that gap is bigger than the
noise. Pairing matters: both models must be scored on exactly the same images.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from evaltk.predictions import PredictionSet

logger = logging.getLogger(__name__)


def bootstrap_ci(
    values: Iterable[float],
    statistic: Callable[[np.ndarray], float] | None = None,
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap interval for one sample.

    Args:
        values: One-dimensional values, for example 0/1 correctness flags.
        statistic: Function of one array. Defaults to the mean.
        n_boot: Number of resamples. At least 100.
        confidence: Interval width in percent.
        seed: Generator seed.

    Returns:
        Dictionary with estimate, lower and upper bounds and settings.

    Raises:
        ValueError: If the sample is empty or an argument is invalid.
    """
    sample = np.asarray(list(values), dtype=float)
    if sample.size == 0:
        raise ValueError("bootstrap needs at least one value")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    if not 0 < confidence < 100:
        raise ValueError("confidence must be between 0 and 100")
    function = statistic or np.mean
    generator = np.random.default_rng(seed)
    estimates = np.empty(n_boot, dtype=float)
    size = sample.size
    for index in range(n_boot):
        draw = sample[generator.integers(0, size, size=size)]
        estimates[index] = function(draw)
    lower = float(np.percentile(estimates, (100.0 - confidence) / 2.0))
    upper = float(np.percentile(estimates, 100.0 - (100.0 - confidence) / 2.0))
    return {
        "estimate": float(function(sample)),
        "lo": lower,
        "hi": upper,
        "n_boot": int(n_boot),
        "confidence": float(confidence),
    }


def accuracy_ci(
    predictions: PredictionSet,
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap interval for accuracy.

    Args:
        predictions: Model predictions.
        n_boot: Number of resamples.
        confidence: Interval width in percent.
        seed: Generator seed.

    Returns:
        Output of :func:`bootstrap_ci` for the mean of 0/1 flags.
    """
    return bootstrap_ci(
        predictions.correct(), np.mean, n_boot=n_boot, confidence=confidence, seed=seed
    )


def _macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: Sequence[str],
) -> float:
    """Macro F1 with zero division treated as zero."""
    return float(f1_score(y_true, y_pred, labels=list(classes), average="macro", zero_division=0))


def macro_f1_ci(
    predictions: PredictionSet,
    n_boot: int = 2000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap interval for macro F1.

    Args:
        predictions: Model predictions.
        n_boot: Number of resamples.
        confidence: Interval width in percent.
        seed: Generator seed.

    Returns:
        Dictionary with the observed macro F1 and its interval.

    Raises:
        ValueError: If ``n_boot`` is below 100.
    """
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    truth = predictions.y_true
    predicted = predictions.y_pred
    estimates = np.empty(n_boot, dtype=float)
    generator = np.random.default_rng(seed)
    size = len(predictions)
    for index in range(n_boot):
        rows = generator.integers(0, size, size=size)
        estimates[index] = _macro_f1(truth[rows], predicted[rows], predictions.classes)
    lower = float(np.percentile(estimates, (100.0 - confidence) / 2.0))
    upper = float(np.percentile(estimates, 100.0 - (100.0 - confidence) / 2.0))
    return {
        "estimate": _macro_f1(truth, predicted, predictions.classes),
        "lo": lower,
        "hi": upper,
        "n_boot": int(n_boot),
        "confidence": float(confidence),
    }


def _metric_for_rows(
    predictions: PredictionSet,
    rows: np.ndarray,
    metric: str,
) -> float:
    """Score one resampled set of row indices."""
    truth = predictions.y_true[rows]
    predicted = predictions.y_pred[rows]
    if metric == "accuracy":
        return float(np.mean(truth == predicted))
    if metric == "macro_f1":
        return _macro_f1(truth, predicted, predictions.classes)
    raise ValueError("metric must be 'accuracy' or 'macro_f1'")


def paired_bootstrap(
    pred_a: PredictionSet,
    pred_b: PredictionSet,
    metric: str = "accuracy",
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two models by resampling the same test rows.

    Args:
        pred_a: First model.
        pred_b: Second model on the same test set.
        metric: ``"accuracy"`` or ``"macro_f1"``.
        n_boot: Number of resamples.
        confidence: Interval width in percent.
        seed: Generator seed.

    Returns:
        Dictionary with both scores, the difference ``a - b``, the interval,
        a two-sided bootstrap p-value and a plain-English conclusion.

    Raises:
        ValueError: If the models are not on the same test set or an argument
            is invalid.
    """
    if len(pred_a) != len(pred_b):
        raise ValueError("models must be compared on the same number of images")
    if not np.array_equal(pred_a.y_true, pred_b.y_true):
        raise ValueError("models must share the same true labels in the same order")
    if metric not in {"accuracy", "macro_f1"}:
        raise ValueError("metric must be 'accuracy' or 'macro_f1'")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")

    generator = np.random.default_rng(seed)
    size = len(pred_a)
    differences = np.empty(n_boot, dtype=float)
    scores_a = np.empty(n_boot, dtype=float)
    scores_b = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        rows = generator.integers(0, size, size=size)
        scores_a[index] = _metric_for_rows(pred_a, rows, metric)
        scores_b[index] = _metric_for_rows(pred_b, rows, metric)
        differences[index] = scores_a[index] - scores_b[index]

    observed_a = _metric_for_rows(pred_a, np.arange(size), metric)
    observed_b = _metric_for_rows(pred_b, np.arange(size), metric)
    observed = observed_a - observed_b
    lower = float(np.percentile(differences, (100.0 - confidence) / 2.0))
    upper = float(np.percentile(differences, 100.0 - (100.0 - confidence) / 2.0))
    centred = np.abs(differences - observed)
    p_value = float((np.count_nonzero(centred >= abs(observed)) + 1) / (n_boot + 1))
    if lower > 0:
        conclusion = "Model A is better on this test set."
    elif upper < 0:
        conclusion = "Model B is better on this test set."
    else:
        conclusion = "The interval includes zero, so the difference could be luck."
    return {
        "metric": metric,
        "accuracy_a": observed_a if metric == "accuracy" else None,
        "accuracy_b": observed_b if metric == "accuracy" else None,
        "score_a": observed_a,
        "score_b": observed_b,
        "difference": observed,
        "lo": lower,
        "hi": upper,
        "p_value": min(1.0, p_value),
        "confidence": float(confidence),
        "n_boot": int(n_boot),
        "conclusion": conclusion,
    }


def mcnemar_test(pred_a: PredictionSet, pred_b: PredictionSet) -> dict[str, Any]:
    """Run McNemar's paired test on the two models' correctness.

    The test uses the exact binomial distribution when there are fewer than 25
    discordant rows and the chi-square approximation with continuity correction
    otherwise.

    Args:
        pred_a: First model.
        pred_b: Second model on the same test set.

    Returns:
        Dictionary with discordant counts ``b`` and ``c``, the statistic, the
        p-value and the method used.

    Raises:
        ValueError: If the models are not on the same test set.
    """
    if len(pred_a) != len(pred_b) or not np.array_equal(pred_a.y_true, pred_b.y_true):
        raise ValueError("models must share the same test set and true labels")
    correct_a = pred_a.correct().astype(bool)
    correct_b = pred_b.correct().astype(bool)
    b = int(np.count_nonzero(correct_a & ~correct_b))
    c = int(np.count_nonzero(~correct_a & correct_b))
    discordant = b + c
    if discordant == 0:
        return {
            "b": 0,
            "c": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "none",
        }
    if discordant < 25:
        p_value = float(stats.binomtest(b, discordant, 0.5).pvalue)
        return {
            "b": b,
            "c": c,
            "statistic": float(b),
            "p_value": p_value,
            "method": "exact binomial",
        }
    statistic = (abs(b - c) - 1.0) ** 2 / discordant
    p_value = float(stats.chi2.sf(statistic, df=1))
    return {
        "b": b,
        "c": c,
        "statistic": float(statistic),
        "p_value": p_value,
        "method": "chi-square with continuity correction",
    }


def comparison_table(
    entries: Sequence[dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Build one table with intervals, parameters, latency and model size.

    Args:
        entries: One dictionary per model with keys ``name``,
            ``predictions`` (a :class:`PredictionSet`) and optional ``meta``.
        n_boot: Bootstrap resamples for both intervals.
        seed: Generator seed.

    Returns:
        DataFrame with one row per model, sorted in the order given.

    Raises:
        ValueError: If an entry lacks predictions.
    """
    rows = []
    for position, entry in enumerate(entries):
        predictions = entry.get("predictions")
        if not isinstance(predictions, PredictionSet):
            raise ValueError("each comparison entry needs a PredictionSet")
        meta = dict(predictions.meta)
        meta.update(entry.get("meta") or {})
        accuracy = accuracy_ci(predictions, n_boot=n_boot, seed=seed + position)
        macro = macro_f1_ci(predictions, n_boot=n_boot, seed=seed + position)
        rows.append(
            {
                "model": str(entry.get("name", meta.get("model", f"model_{position}"))),
                "n": len(predictions),
                "accuracy": accuracy["estimate"],
                "accuracy_lo": accuracy["lo"],
                "accuracy_hi": accuracy["hi"],
                "macro_f1": macro["estimate"],
                "macro_f1_lo": macro["lo"],
                "macro_f1_hi": macro["hi"],
                "parameters": meta.get("parameters"),
                "ms_per_image": meta.get("ms_per_image"),
                "size_mb": meta.get("size_mb"),
            }
        )
    return pd.DataFrame(rows)


def format_interval(estimate: float, lower: float, upper: float) -> str:
    """Format a value and interval for a report table."""
    return f"{estimate:.3f} [{lower:.3f}, {upper:.3f}]"
