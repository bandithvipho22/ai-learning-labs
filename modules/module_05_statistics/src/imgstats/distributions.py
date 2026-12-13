"""Probability simulations used in Lesson 5.2.

Every simulation takes an explicit ``seed`` and uses
``numpy.random.Generator``. Two runs with the same seed produce the same
numbers, which makes lessons and tests repeatable.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _generator(seed: int) -> np.random.Generator:
    """Return a NumPy generator for ``seed``."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return np.random.default_rng(seed)


def simulate_normal(
    mu: float = 120.0,
    sigma: float = 25.0,
    n: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Draw brightness-like values from a normal distribution.

    Args:
        mu: Population mean.
        sigma: Population standard deviation. Must be non-negative.
        n: Number of draws. Must be positive.
        seed: Generator seed.

    Returns:
        One-dimensional array of ``n`` values.

    Raises:
        ValueError: If ``sigma`` is negative or ``n`` is not positive.
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if n < 1:
        raise ValueError("n must be positive")
    return _generator(seed).normal(mu, sigma, n)


def simulate_exponential(
    scale: float = 1.0,
    n: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Draw right-skewed values from an exponential distribution.

    Args:
        scale: Mean of the distribution. Must be positive.
        n: Number of draws. Must be positive.
        seed: Generator seed.

    Returns:
        One-dimensional array of ``n`` values.

    Raises:
        ValueError: If ``scale`` is not positive or ``n`` is not positive.
    """
    if scale <= 0:
        raise ValueError("scale must be positive")
    if n < 1:
        raise ValueError("n must be positive")
    return _generator(seed).exponential(scale, n)


def simulate_binomial(
    trials: int = 10,
    probability: float = 0.5,
    n: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Count successes in ``trials`` attempts, repeated ``n`` times.

    Args:
        trials: Number of attempts per draw. Must be positive.
        probability: Success probability in the closed range 0 to 1.
        n: Number of draws. Must be positive.
        seed: Generator seed.

    Returns:
        Integer array of success counts.

    Raises:
        ValueError: If an argument is outside its valid range.
    """
    if trials < 1:
        raise ValueError("trials must be positive")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if n < 1:
        raise ValueError("n must be positive")
    return _generator(seed).binomial(trials, probability, n)


def empirical_rule(values: Iterable[float]) -> dict[str, object]:
    """Measure the share of values within 1, 2 and 3 standard deviations.

    Args:
        values: Sample values.

    Returns:
        Dictionary with measured and expected percentages under a normal
        distribution, plus the sample mean and standard deviation.

    Raises:
        ValueError: If fewer than two values are supplied.
    """
    sample = np.asarray(list(values), dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size < 2:
        raise ValueError("at least two finite values are required")
    mean = float(sample.mean())
    standard_deviation = float(sample.std(ddof=1))
    measured = {}
    for k in (1, 2, 3):
        measured[f"within_{k}"] = float(
            np.mean(np.abs(sample - mean) <= k * standard_deviation) * 100.0
        )
    expected = {"within_1": 68.27, "within_2": 95.45, "within_3": 99.73}
    return {
        "n": int(sample.size),
        "mean": mean,
        "std": standard_deviation,
        "measured": measured,
        "expected": expected,
    }


def zscore(values: Iterable[float]) -> np.ndarray:
    """Convert values to z-scores using the sample mean and deviation.

    Args:
        values: Numeric values.

    Returns:
        Array of z-scores. A constant input returns zeros instead of dividing
        by zero.
    """
    sample = np.asarray(list(values), dtype=float)
    if sample.size == 0:
        return np.array([], dtype=float)
    standard_deviation = float(sample.std(ddof=1)) if sample.size > 1 else 0.0
    if not np.isfinite(standard_deviation) or standard_deviation == 0.0:
        return np.zeros(sample.shape, dtype=float)
    return (sample - sample.mean()) / standard_deviation


def flag_outliers(values: Iterable[float], threshold: float = 3.0) -> np.ndarray:
    """Return a boolean mask for values with ``|z| > threshold``.

    Args:
        values: Numeric values.
        threshold: Positive z-score cut-off.

    Returns:
        Boolean array, one entry per input value.

    Raises:
        ValueError: If ``threshold`` is not positive.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    return np.abs(zscore(values)) > threshold


def clt_experiment(
    distribution: str = "exponential",
    sample_sizes: Iterable[int] = (1, 5, 30, 100),
    n_samples: int = 2000,
    seed: int = 42,
    scale: float = 1.0,
) -> dict[int, np.ndarray]:
    """Simulate the distribution of sample means for several sample sizes.

    Args:
        distribution: ``"exponential"`` (skewed) or ``"normal"`` (symmetric).
        sample_sizes: Sample sizes to simulate. Each must be positive.
        n_samples: Number of repeated samples per size.
        seed: Generator seed.
        scale: Scale for the exponential distribution.

    Returns:
        Mapping of sample size to an array of ``n_samples`` means.

    Raises:
        ValueError: If the distribution name or a size is invalid.
    """
    if distribution not in {"exponential", "normal"}:
        raise ValueError("distribution must be 'exponential' or 'normal'")
    sizes = [int(size) for size in sample_sizes]
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("sample sizes must be positive integers")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")

    generator = _generator(seed)
    results: dict[int, np.ndarray] = {}
    for size in sizes:
        if distribution == "exponential":
            draws = generator.exponential(scale=scale, size=(n_samples, size))
        else:
            draws = generator.normal(loc=0.0, scale=scale, size=(n_samples, size))
        results[size] = draws.mean(axis=1)
    logger.info("CLT experiment finished for sizes %s", sizes)
    return results


def clt_summary(
    means_by_size: dict[int, np.ndarray],
    population_std: float,
) -> pd.DataFrame:
    """Tabulate the spread of sample means against the standard error.

    Args:
        means_by_size: Output of :func:`clt_experiment`.
        population_std: Standard deviation of one observation.

    Returns:
        Table with sample size, simulated spread, theory and the ratio.
    """
    rows = []
    for size in sorted(means_by_size):
        means = np.asarray(means_by_size[size], dtype=float)
        observed = float(means.std(ddof=1))
        theory = population_std / np.sqrt(size)
        rows.append(
            {
                "sample_size": size,
                "sd_of_means": observed,
                "standard_error": float(theory),
                "ratio": observed / theory if theory else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def softmax(logits: Iterable[float]) -> np.ndarray:
    """Turn raw scores into probabilities that sum to one.

    The maximum score is subtracted first so large logits do not overflow.

    Args:
        logits: One-dimensional scores.

    Returns:
        Probability array with the same length, summing to 1.

    Raises:
        ValueError: If no values are supplied.
    """
    scores = np.asarray(list(logits), dtype=float)
    if scores.size == 0:
        raise ValueError("at least one logit is required")
    shifted = scores - scores.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def standard_error(values: Iterable[float]) -> float:
    """Return the standard error of the mean, ``std / sqrt(n)``.

    Args:
        values: Sample values.

    Returns:
        Standard error, or ``nan`` when fewer than two values are supplied.
    """
    sample = np.asarray(list(values), dtype=float)
    if sample.size < 2:
        return float("nan")
    return float(sample.std(ddof=1) / np.sqrt(sample.size))


def se_demo(
    sample_sizes: Iterable[int] = (5, 20, 100),
    repetitions: int = 500,
    distribution: str = "exponential",
    seed: int = 42,
) -> pd.DataFrame:
    """Compare the observed spread of means with the standard error formula.

    Args:
        sample_sizes: Sample sizes to simulate.
        repetitions: Number of samples per size.
        distribution: ``"exponential"`` or ``"normal"``.
        seed: Generator seed.

    Returns:
        DataFrame with sample size, standard deviation of repeated means,
        theoretical standard error and their ratio.

    Raises:
        ValueError: If an argument is invalid.
    """
    sizes = [int(size) for size in sample_sizes]
    if any(size < 1 for size in sizes):
        raise ValueError("sample sizes must be positive")
    if repetitions < 2:
        raise ValueError("repetitions must be at least two")
    generator = _generator(seed)
    rows = []
    for size in sizes:
        if distribution == "exponential":
            draws = generator.exponential(scale=1.0, size=(repetitions, size))
            population_std = 1.0
        elif distribution == "normal":
            draws = generator.normal(loc=0.0, scale=1.0, size=(repetitions, size))
            population_std = 1.0
        else:
            raise ValueError("distribution must be 'exponential' or 'normal'")
        observed = float(draws.mean(axis=1).std(ddof=1))
        theory = population_std / np.sqrt(size)
        rows.append(
            {
                "sample_size": size,
                "sd_of_means": observed,
                "standard_error": theory,
                "ratio": observed / theory,
            }
        )
    return pd.DataFrame(rows)
