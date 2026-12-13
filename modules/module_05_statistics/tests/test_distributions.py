"""Probability simulation tests with fixed seeds and loose tolerances."""

from __future__ import annotations

import numpy as np
import pytest

from imgstats.distributions import (
    clt_experiment,
    clt_summary,
    empirical_rule,
    flag_outliers,
    se_demo,
    simulate_binomial,
    simulate_exponential,
    simulate_normal,
    softmax,
    standard_error,
    zscore,
)


def test_simulations_are_reproducible() -> None:
    first = simulate_normal(120.0, 25.0, 500, seed=3)
    second = simulate_normal(120.0, 25.0, 500, seed=3)
    other = simulate_normal(120.0, 25.0, 500, seed=4)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_normal_moments_and_empirical_rule() -> None:
    sample = simulate_normal(100.0, 15.0, 20000, seed=42)
    assert sample.mean() == pytest.approx(100.0, abs=0.5)
    assert sample.std(ddof=1) == pytest.approx(15.0, abs=0.4)
    rule = empirical_rule(sample)
    assert 66.5 <= rule["measured"]["within_1"] <= 70.0
    assert 94.0 <= rule["measured"]["within_2"] <= 96.5
    assert 99.0 <= rule["measured"]["within_3"] <= 100.0
    assert rule["expected"]["within_2"] == 95.45


def test_exponential_and_binomial_moments() -> None:
    exponential = simulate_exponential(scale=2.0, n=5000, seed=8)
    assert exponential.mean() == pytest.approx(2.0, rel=0.08)
    assert exponential.min() >= 0.0
    binomial = simulate_binomial(trials=10, probability=0.3, n=5000, seed=8)
    assert binomial.mean() == pytest.approx(3.0, abs=0.15)
    assert binomial.min() >= 0
    assert binomial.max() <= 10


def test_invalid_simulation_arguments() -> None:
    with pytest.raises(ValueError):
        simulate_normal(sigma=-1.0)
    with pytest.raises(ValueError):
        simulate_exponential(scale=0.0)
    with pytest.raises(ValueError):
        simulate_binomial(probability=1.5)


def test_softmax_is_a_probability_distribution() -> None:
    probabilities = softmax([2.0, 1.0, 0.1])
    assert probabilities.sum() == pytest.approx(1.0)
    assert np.all(probabilities > 0)
    shifted = softmax([102.0, 101.0, 100.1])
    assert np.allclose(probabilities, shifted)


def test_zscore_and_outlier_flag() -> None:
    values = [10.0] * 20 + [100.0]
    scores = zscore(values)
    assert scores.mean() == pytest.approx(0.0)
    assert np.count_nonzero(flag_outliers(values, threshold=2.0)) == 1
    assert np.count_nonzero(flag_outliers([5.0, 5.0, 5.0])) == 0


def test_clt_spread_shrinks_with_sample_size() -> None:
    means = clt_experiment("exponential", (1, 5, 30, 100), n_samples=3000, seed=42)
    spreads = {size: float(values.std(ddof=1)) for size, values in means.items()}
    assert spreads[1] > spreads[5] > spreads[30] > spreads[100]
    assert 0.05 <= spreads[100] / spreads[1] <= 0.2
    summary = clt_summary(means, population_std=1.0)
    assert (summary["ratio"].between(0.8, 1.2)).all()


def test_standard_error_demo_matches_formula() -> None:
    table = se_demo((5, 20, 100), repetitions=400, seed=42)
    assert (table["ratio"].between(0.7, 1.3)).all()
    assert standard_error([1.0, 2.0, 3.0, 4.0]) == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2.0)
    assert np.isnan(standard_error([1.0]))
