"""Confidence intervals, paired bootstrap comparison, and McNemar significance test."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from evaltk.predictions import PredictionSet


def bootstrap_ci(
    values: Iterable[float],
    statistic: Callable[[np.ndarray], float] | None = None,
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Compute percentile bootstrap confidence interval for one dimensional values."""
    sample = np.asarray(list(values), dtype=float)
    if sample.size == 0:
        raise ValueError("bootstrap needs at least one value")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    if not 0 < confidence < 100:
        raise ValueError("confidence must be between 0 and 100")
    fn = statistic or np.mean
    rng = np.random.default_rng(seed)
    size = sample.size
    estimates = np.array([fn(sample[rng.integers(0, size, size=size)]) for _ in range(n_boot)])
    alpha = (100.0 - confidence) / 2.0
    return {
        "estimate": float(fn(sample)),
        "lo": float(np.percentile(estimates, alpha)),
        "hi": float(np.percentile(estimates, 100.0 - alpha)),
        "n_boot": int(n_boot),
        "confidence": float(confidence),
    }


def accuracy_ci(
    predictions: PredictionSet,
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Compute bootstrap confidence interval for overall accuracy."""
    return bootstrap_ci(
        predictions.correct(), np.mean, n_boot=n_boot, confidence=confidence, seed=seed
    )


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str]) -> float:
    return float(f1_score(y_true, y_pred, labels=list(classes), average="macro", zero_division=0))


def macro_f1_ci(
    predictions: PredictionSet,
    n_boot: int = 2000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Compute bootstrap confidence interval for macro F1 score."""
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")
    truth, predicted = predictions.y_true, predictions.y_pred
    rng = np.random.default_rng(seed)
    size = len(predictions)
    estimates = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        rows = rng.integers(0, size, size=size)
        estimates[i] = _macro_f1(truth[rows], predicted[rows], predictions.classes)
    alpha = (100.0 - confidence) / 2.0
    return {
        "estimate": _macro_f1(truth, predicted, predictions.classes),
        "lo": float(np.percentile(estimates, alpha)),
        "hi": float(np.percentile(estimates, 100.0 - alpha)),
        "n_boot": int(n_boot),
        "confidence": float(confidence),
    }


def _metric_for_rows(predictions: PredictionSet, rows: np.ndarray, metric: str) -> float:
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
    """Compare two models via paired bootstrap resampling over shared test rows."""
    if len(pred_a) != len(pred_b) or not np.array_equal(pred_a.y_true, pred_b.y_true):
        raise ValueError("models must share identical test rows and true labels")
    if metric not in {"accuracy", "macro_f1"}:
        raise ValueError("metric must be 'accuracy' or 'macro_f1'")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")

    rng = np.random.default_rng(seed)
    size = len(pred_a)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        rows = rng.integers(0, size, size=size)
        diffs[i] = _metric_for_rows(pred_a, rows, metric) - _metric_for_rows(pred_b, rows, metric)

    all_rows = np.arange(size)
    score_a = _metric_for_rows(pred_a, all_rows, metric)
    score_b = _metric_for_rows(pred_b, all_rows, metric)
    observed = score_a - score_b
    alpha = (100.0 - confidence) / 2.0
    lower = float(np.percentile(diffs, alpha))
    upper = float(np.percentile(diffs, 100.0 - alpha))
    p_value = float(
        (np.count_nonzero(np.abs(diffs - observed) >= abs(observed)) + 1) / (n_boot + 1)
    )

    if lower > 0:
        conclusion = "Model A is better on this test set."
    elif upper < 0:
        conclusion = "Model B is better on this test set."
    else:
        conclusion = "The interval includes zero, so the difference could be luck."

    return {
        "metric": metric,
        "accuracy_a": score_a if metric == "accuracy" else None,
        "accuracy_b": score_b if metric == "accuracy" else None,
        "score_a": score_a,
        "score_b": score_b,
        "difference": observed,
        "lo": lower,
        "hi": upper,
        "p_value": min(1.0, p_value),
        "confidence": float(confidence),
        "n_boot": int(n_boot),
        "conclusion": conclusion,
    }


def mcnemar_test(pred_a: PredictionSet, pred_b: PredictionSet) -> dict[str, Any]:
    """Run McNemar paired test using exact binomial below 25 discordant rows."""
    if len(pred_a) != len(pred_b) or not np.array_equal(pred_a.y_true, pred_b.y_true):
        raise ValueError("models must share the same test set and true labels")
    correct_a = pred_a.correct().astype(bool)
    correct_b = pred_b.correct().astype(bool)
    b = int(np.count_nonzero(correct_a & ~correct_b))
    c = int(np.count_nonzero(~correct_a & correct_b))
    discordant = b + c
    if discordant == 0:
        return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "method": "none"}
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
    """Build comparison DataFrame with intervals, parameters, latency, and size."""
    rows = []
    for pos, entry in enumerate(entries):
        predictions = entry.get("predictions")
        if not isinstance(predictions, PredictionSet):
            raise ValueError("each comparison entry needs a PredictionSet")
        meta = {**predictions.meta, **(entry.get("meta") or {})}
        accuracy = accuracy_ci(predictions, n_boot=n_boot, seed=seed + pos)
        macro = macro_f1_ci(predictions, n_boot=n_boot, seed=seed + pos)
        rows.append(
            {
                "model": str(entry.get("name", meta.get("model", f"model_{pos}"))),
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
