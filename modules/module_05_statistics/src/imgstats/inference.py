"""Inferential statistics: tests, correlation, bootstrap and comparison.

The functions return dictionaries with the numbers and one plain-English
sentence. The sentence is a teaching aid, not an automatic decision: always
read the effect size and the confidence interval too.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def _clean_pair(
    a: Iterable[float],
    b: Iterable[float],
    label_a: str,
    label_b: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate two samples and drop non-finite values."""
    first = np.asarray(list(a), dtype=float)
    second = np.asarray(list(b), dtype=float)
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    if first.size < 2 or second.size < 2:
        raise ValueError(f"{label_a} and {label_b} each need at least two finite values")
    return first, second


def cohens_d(a: Iterable[float], b: Iterable[float]) -> float:
    """Return Cohen's d for the difference between two independent samples.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Difference in means divided by the pooled standard deviation. A
        positive value means ``a`` has the larger mean. Returns ``0.0`` when
        both samples are constant.

    Raises:
        ValueError: If either sample has fewer than two values.
    """
    first = np.asarray(list(a), dtype=float)
    second = np.asarray(list(b), dtype=float)
    if first.size < 2 or second.size < 2:
        raise ValueError("both samples need at least two values")
    n_first, n_second = first.size, second.size
    pooled_variance = ((n_first - 1) * first.var(ddof=1) + (n_second - 1) * second.var(ddof=1)) / (
        n_first + n_second - 2
    )
    if pooled_variance <= 0:
        return 0.0
    return float((first.mean() - second.mean()) / np.sqrt(pooled_variance))


def _p_text(p_value: float) -> str:
    """Format a p-value without printing a misleading zero."""
    return "p < 0.0001" if p_value < 0.0001 else f"p={p_value:.4f}"


def describe_effect(d: float) -> str:
    """Describe a Cohen's d value in everyday words."""
    magnitude = abs(d)
    if magnitude < 0.2:
        return "negligible"
    if magnitude < 0.5:
        return "small"
    if magnitude < 0.8:
        return "medium"
    return "large"


def welch_ttest(
    a: Iterable[float],
    b: Iterable[float],
    label_a: str = "group A",
    label_b: str = "group B",
    feature: str = "value",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare two means with Welch's t-test, which does not assume equal spread.

    Args:
        a: Values for the first group.
        b: Values for the second group.
        label_a: Name of the first group for the explanation.
        label_b: Name of the second group.
        feature: Feature name used in the explanation.
        alpha: Significance level used in the wording.

    Returns:
        Dictionary with means, difference, t statistic, degrees of freedom,
        p-value, effect size and a plain-English interpretation.

    Raises:
        ValueError: If a group has fewer than two finite values.
    """
    first, second = _clean_pair(a, b, label_a, label_b)
    result = stats.ttest_ind(first, second, equal_var=False)
    difference = float(first.mean() - second.mean())
    d_value = cohens_d(first, second)
    significant = bool(result.pvalue < alpha)
    if significant:
        direction = "higher" if difference > 0 else "lower"
        sentence = (
            f"{feature.capitalize()} is {direction} for {label_a} than for {label_b} "
            f"by {abs(difference):.2f} on average. If the groups were truly the same, "
            f"a gap this large would appear with probability {_p_text(result.pvalue)}, which is "
            f"below {alpha}. The difference is unlikely to be luck, but the effect size is "
            f"{describe_effect(d_value)} (Cohen's d={d_value:.2f})."
        )
    else:
        sentence = (
            f"There is no clear difference in {feature} between {label_a} and {label_b}: "
            f"the gap in means is {difference:.2f} with {_p_text(result.pvalue)}. "
            f"That does not prove the groups are identical; it means this sample does not "
            f"provide enough evidence."
        )
    return {
        "test": "Welch t-test",
        "label_a": label_a,
        "label_b": label_b,
        "n_a": int(first.size),
        "n_b": int(second.size),
        "mean_a": float(first.mean()),
        "mean_b": float(second.mean()),
        "difference": difference,
        "t": float(result.statistic),
        "dof": float(result.df),
        "p_value": float(result.pvalue),
        "cohens_d": d_value,
        "effect": describe_effect(d_value),
        "significant": significant,
        "alpha": alpha,
        "interpretation": sentence,
    }


def mannwhitney(
    a: Iterable[float],
    b: Iterable[float],
    label_a: str = "group A",
    label_b: str = "group B",
    feature: str = "value",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare two distributions with the Mann-Whitney U rank test.

    The test asks whether values from one group tend to be larger than values
    from the other. It is a useful check when a histogram is clearly skewed or
    when a few extreme values would dominate a t-test.

    Args:
        a: Values for the first group.
        b: Values for the second group.
        label_a: Name of the first group.
        label_b: Name of the second group.
        feature: Feature name used in the explanation.
        alpha: Significance level used in the wording.

    Returns:
        Dictionary with medians, U statistic, p-value and an interpretation.

    Raises:
        ValueError: If a group has fewer than two finite values.
    """
    first, second = _clean_pair(a, b, label_a, label_b)
    result = stats.mannwhitneyu(first, second, alternative="two-sided")
    significant = bool(result.pvalue < alpha)
    if significant:
        sentence = (
            f"Typical {feature} ranks differ between {label_a} and {label_b} "
            f"(medians {np.median(first):.2f} and {np.median(second):.2f}; "
            f"{_p_text(result.pvalue)}). The rank test does not assume a normal curve, so it is "
            "a good cross-check for skewed values."
        )
    else:
        sentence = (
            f"The rank test finds no clear difference in {feature} between {label_a} and "
            f"{label_b} ({_p_text(result.pvalue)}). Look at the histograms before concluding "
            "that the groups are the same."
        )
    return {
        "test": "Mann-Whitney U",
        "label_a": label_a,
        "label_b": label_b,
        "n_a": int(first.size),
        "n_b": int(second.size),
        "median_a": float(np.median(first)),
        "median_b": float(np.median(second)),
        "u": float(result.statistic),
        "p_value": float(result.pvalue),
        "significant": significant,
        "alpha": alpha,
        "interpretation": sentence,
    }


def correlation_matrix(
    frame: pd.DataFrame,
    columns: Iterable[str] | None = None,
    method: str = "pearson",
) -> pd.DataFrame:
    """Return a correlation matrix for numeric columns.

    Args:
        frame: Feature table.
        columns: Columns to include. Defaults to every numeric column.
        method: ``"pearson"`` for linear correlation or ``"spearman"`` for rank
            correlation.

    Returns:
        Square DataFrame of correlation coefficients.

    Raises:
        ValueError: If the method is unknown or fewer than two columns remain.
    """
    if method not in {"pearson", "spearman"}:
        raise ValueError("method must be 'pearson' or 'spearman'")
    chosen = list(columns) if columns is not None else frame.select_dtypes("number").columns
    chosen = [column for column in chosen if column in frame.columns]
    if len(chosen) < 2:
        raise ValueError("at least two numeric columns are required")
    return frame[chosen].corr(method=method)


def correlation_pair(
    a: Iterable[float],
    b: Iterable[float],
    method: str = "pearson",
) -> dict[str, float]:
    """Test one pair of columns for correlation.

    Args:
        a: First variable.
        b: Second variable.
        method: ``"pearson"`` or ``"spearman"``.

    Returns:
        Dictionary with the coefficient, p-value and sample size.

    Raises:
        ValueError: If the method is unknown or the samples are too short.
    """
    first = np.asarray(list(a), dtype=float)
    second = np.asarray(list(b), dtype=float)
    if first.size != second.size or first.size < 3:
        raise ValueError("the two variables need matching lengths of at least three")
    if method == "pearson":
        result = stats.pearsonr(first, second)
    elif method == "spearman":
        result = stats.spearmanr(first, second)
    else:
        raise ValueError("method must be 'pearson' or 'spearman'")
    return {
        "r": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(first.size),
    }


def bootstrap_ci(
    values: Iterable[float],
    statistic: Callable[[np.ndarray], float] | None = None,
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Estimate a confidence interval by resampling with replacement.

    The bootstrap treats the sample as a stand-in for the population. Resample
    it many times, compute the statistic each time, and take the middle
    ``confidence`` percent of the results.

    Args:
        values: One-dimensional sample, for example 0/1 correctness flags.
        statistic: Function of one array returning a float. Defaults to the
            mean, which is the accuracy for 0/1 values.
        n_boot: Number of resamples. Must be at least 100.
        confidence: Interval width in percent, between 0 and 100.
        seed: Generator seed.

    Returns:
        Dictionary with the observed estimate, lower and upper bounds, the
        number of resamples and the confidence level.

    Raises:
        ValueError: If the sample is empty or an argument is out of range.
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
    size = sample.size
    estimates = np.empty(n_boot, dtype=float)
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


def bootstrap_accuracy_ci(
    correct: Iterable[float],
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap confidence interval for accuracy from 0/1 correctness flags.

    Args:
        correct: One value per test image: 1 for correct, 0 for wrong.
        n_boot: Number of resamples.
        confidence: Interval width in percent.
        seed: Generator seed.

    Returns:
        Output of :func:`bootstrap_ci` using the mean.
    """
    return bootstrap_ci(correct, np.mean, n_boot=n_boot, confidence=confidence, seed=seed)


def load_predictions(path: str | Path) -> pd.DataFrame:
    """Load a predictions CSV with ``y_true`` and ``y_pred`` columns.

    Args:
        path: CSV path.

    Returns:
        The table as a DataFrame.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If the required columns are absent.
    """
    predictions_path = Path(path)
    if not predictions_path.is_file():
        raise FileNotFoundError(predictions_path)
    frame = pd.read_csv(predictions_path)
    missing = {"y_true", "y_pred"} - set(frame.columns)
    if missing:
        raise ValueError(f"predictions file is missing columns: {sorted(missing)}")
    return frame


def prediction_correct(predictions: Any) -> np.ndarray:
    """Convert predictions into 0/1 correctness flags.

    Args:
        predictions: DataFrame with ``y_true`` and ``y_pred``, or a DataFrame
            with a ``correct`` column, or a 1-D array of zeros and ones.

    Returns:
        Integer array of zeros and ones.

    Raises:
        ValueError: If the input shape or values are not understood.
    """
    if isinstance(predictions, pd.DataFrame):
        if {"y_true", "y_pred"} <= set(predictions.columns):
            values = (predictions["y_true"] == predictions["y_pred"]).to_numpy(dtype=int)
            return values
        if "correct" in predictions.columns:
            values = predictions["correct"].to_numpy(dtype=float)
        else:
            raise ValueError("predictions need y_true/y_pred or a correct column")
    else:
        values = np.asarray(predictions, dtype=float).ravel()
    if not np.all(np.isin(values, [0.0, 1.0])):
        raise ValueError("correctness values must be 0 or 1")
    return values.astype(int)


def compare_models(
    pred_a: Any,
    pred_b: Any,
    n_boot: int = 5000,
    confidence: float = 95.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare two models on the same images with a paired bootstrap.

    The two prediction sets must have the same length and describe the same
    images. Resampling rows (not each model separately) preserves the pairing:
    an image that is hard for both models stays hard in every resample.

    Args:
        pred_a: DataFrame with ``y_true``/``y_pred`` or a 0/1 array.
        pred_b: Second model, same length as ``pred_a``.
        n_boot: Number of resamples.
        confidence: Interval width in percent.
        seed: Generator seed.

    Returns:
        Dictionary with both accuracies, the difference ``a - b``, its interval
        and a two-sided bootstrap p-value.

    Raises:
        ValueError: If the two inputs have different lengths or no resamples
            are requested.
    """
    first = prediction_correct(pred_a)
    second = prediction_correct(pred_b)
    if first.size != second.size:
        raise ValueError("models must be compared on the same number of images")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100")

    generator = np.random.default_rng(seed)
    size = first.size
    differences = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        rows = generator.integers(0, size, size=size)
        differences[index] = first[rows].mean() - second[rows].mean()
    observed = float(first.mean() - second.mean())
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
        "accuracy_a": float(first.mean()),
        "accuracy_b": float(second.mean()),
        "difference": observed,
        "lo": lower,
        "hi": upper,
        "p_value": min(1.0, p_value),
        "confidence": float(confidence),
        "n_boot": int(n_boot),
        "conclusion": conclusion,
    }


def multiple_testing_demo(
    n_tests: int = 20,
    sample_size: int = 60,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Show how often 20 tests find a false positive under the null.

    Every test draws two samples from the same normal distribution. There is no
    real difference, so every significant result is a false positive. With
    ``alpha=0.05`` and 20 independent tests, about one is expected.

    Args:
        n_tests: Number of tests to simulate.
        sample_size: Size of each simulated group.
        alpha: Uncorrected significance level.
        seed: Generator seed.

    Returns:
        Dictionary with all p-values, the count of false positives, the expected
        count and the Bonferroni threshold.

    Raises:
        ValueError: If a count or the significance level is invalid.
    """
    if n_tests < 1 or sample_size < 3:
        raise ValueError("n_tests must be positive and sample_size at least three")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    generator = np.random.default_rng(seed)
    p_values = []
    for _ in range(n_tests):
        first = generator.normal(0.0, 1.0, sample_size)
        second = generator.normal(0.0, 1.0, sample_size)
        p_values.append(float(stats.ttest_ind(first, second, equal_var=False).pvalue))
    bonferroni = alpha / n_tests
    false_positives = int(sum(value < alpha for value in p_values))
    return {
        "n_tests": n_tests,
        "alpha": alpha,
        "p_values": p_values,
        "false_positives": false_positives,
        "expected_false_positives": n_tests * alpha,
        "bonferroni_threshold": bonferroni,
        "significant_after_correction": int(sum(value < bonferroni for value in p_values)),
    }


def bonferroni(p_values: Iterable[float], alpha: float = 0.05) -> dict[str, Any]:
    """Apply the Bonferroni correction to a family of p-values.

    Args:
        p_values: P-values from all tests in the family.
        alpha: Family-wise error rate.

    Returns:
        Dictionary with the threshold, the number of raw and corrected
        significant results and the adjusted p-values.

    Raises:
        ValueError: If the list is empty or ``alpha`` is invalid.
    """
    values = [float(value) for value in p_values]
    if not values:
        raise ValueError("at least one p-value is required")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    threshold = alpha / len(values)
    return {
        "threshold": threshold,
        "raw_significant": int(sum(value < alpha for value in values)),
        "corrected_significant": int(sum(value < threshold for value in values)),
        "adjusted": [min(1.0, value * len(values)) for value in values],
    }
