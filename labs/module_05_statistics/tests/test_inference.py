"""Inferential statistics tests, including scipy cross-checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from imgstats.inference import (
    bonferroni,
    bootstrap_accuracy_ci,
    bootstrap_ci,
    cohens_d,
    compare_models,
    correlation_matrix,
    correlation_pair,
    load_predictions,
    mannwhitney,
    multiple_testing_demo,
    welch_ttest,
)


def test_welch_matches_scipy() -> None:
    first = np.array([10.0, 12.0, 11.0, 13.0, 9.0, 10.5])
    second = np.array([15.0, 16.0, 14.0, 17.0, 15.5])
    result = welch_ttest(first, second, "cat", "dog", "brightness")
    reference = stats.ttest_ind(first, second, equal_var=False)
    assert result["t"] == pytest.approx(float(reference.statistic))
    assert result["p_value"] == pytest.approx(float(reference.pvalue))
    assert result["dof"] == pytest.approx(float(reference.df))
    assert result["difference"] == pytest.approx(first.mean() - second.mean())
    assert result["significant"] is True
    assert "cat" in result["interpretation"]


def test_mannwhitney_matches_scipy() -> None:
    first = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    second = np.array([6.0, 7.0, 8.0, 9.0, 10.0])
    result = mannwhitney(first, second, "cat", "dog", "sharpness")
    reference = stats.mannwhitneyu(first, second, alternative="two-sided")
    assert result["u"] == pytest.approx(float(reference.statistic))
    assert result["p_value"] == pytest.approx(float(reference.pvalue))
    assert result["significant"] is True


def test_cohens_d_known_values() -> None:
    assert cohens_d([2.0, 3.0, 4.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert cohens_d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_correlation_methods() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
    pearson = correlation_pair(x, y, "pearson")
    spearman = correlation_pair(x, y, "spearman")
    assert pearson["r"] == pytest.approx(1.0)
    assert spearman["r"] == pytest.approx(1.0)
    frame = pd.DataFrame({"x": x, "y": y, "z": y[::-1]})
    matrix = correlation_matrix(frame, method="pearson")
    assert matrix.loc["x", "y"] == pytest.approx(1.0)
    assert matrix.loc["x", "z"] == pytest.approx(-1.0)
    assert np.allclose(np.diag(matrix), 1.0)


def test_bootstrap_ci_contains_estimate_for_accuracy() -> None:
    correctness = np.array([1] * 80 + [0] * 20)
    result = bootstrap_accuracy_ci(correctness, n_boot=1000, seed=7)
    assert result["estimate"] == pytest.approx(0.8)
    assert result["lo"] < 0.8 < result["hi"]
    assert result["lo"] >= 0.0
    assert result["hi"] <= 1.0


def test_bootstrap_coverage_is_close_to_95_percent() -> None:
    generator = np.random.default_rng(2024)
    hits = 0
    repetitions = 80
    for _ in range(repetitions):
        sample = generator.binomial(1, 0.8, 100)
        interval = bootstrap_accuracy_ci(sample, n_boot=300, seed=11)
        if interval["lo"] <= 0.8 <= interval["hi"]:
            hits += 1
    coverage = hits / repetitions
    assert 0.85 <= coverage <= 1.0


def test_compare_models_detects_real_gap() -> None:
    generator = np.random.default_rng(3)
    strong = (generator.random(400) < 0.9).astype(int)
    weak = (generator.random(400) < 0.6).astype(int)
    result = compare_models(strong, weak, n_boot=500, seed=1)
    assert result["accuracy_a"] > result["accuracy_b"]
    assert result["lo"] > 0
    assert result["p_value"] < 0.05
    assert result["conclusion"].startswith("Model A")


def test_compare_identical_models_has_no_winner() -> None:
    generator = np.random.default_rng(4)
    flags = (generator.random(200) < 0.8).astype(int)
    result = compare_models(flags, flags, n_boot=300, seed=2)
    assert result["difference"] == pytest.approx(0.0)
    assert result["lo"] <= 0.0 <= result["hi"]
    assert result["p_value"] == pytest.approx(1.0)
    assert "could be luck" in result["conclusion"]


def test_compare_models_requires_same_test_set() -> None:
    with pytest.raises(ValueError):
        compare_models(np.ones(10), np.ones(11))


def test_multiple_testing_demo_finds_about_one_false_positive() -> None:
    result = multiple_testing_demo(n_tests=20, sample_size=60, seed=1)
    assert result["expected_false_positives"] == pytest.approx(1.0)
    assert result["false_positives"] == 1
    assert len(result["p_values"]) == 20
    assert result["bonferroni_threshold"] == pytest.approx(0.0025)


def test_bonferroni_correction() -> None:
    result = bonferroni([0.001, 0.02, 0.6], alpha=0.05)
    assert result["threshold"] == pytest.approx(0.05 / 3)
    assert result["raw_significant"] == 2
    assert result["corrected_significant"] == 1
    assert result["adjusted"][0] == pytest.approx(0.003)


def test_load_predictions_round_trip(tmp_path) -> None:
    frame = pd.DataFrame({"file": ["a", "b"], "y_true": ["cat", "dog"], "y_pred": ["cat", "cat"]})
    path = tmp_path / "predictions.csv"
    frame.to_csv(path, index=False)
    loaded = load_predictions(path)
    assert len(loaded) == 2
    assert list(loaded.columns) == ["file", "y_true", "y_pred"]
    with pytest.raises(FileNotFoundError):
        load_predictions(tmp_path / "missing.csv")


def test_bootstrap_rejects_empty_sample() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([])
