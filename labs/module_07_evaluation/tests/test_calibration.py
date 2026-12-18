"""Calibration tests with perfect and deliberately overconfident predictions."""

from __future__ import annotations

import numpy as np
import pytest

from evaltk.calibration import (
    brier_score,
    calibration_summary,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_bins,
)
from evaltk.predictions import PredictionSet


def _prediction_set(y_true: np.ndarray, probs: np.ndarray) -> PredictionSet:
    classes = ["cat", "dog"]
    y_pred = np.asarray([classes[index] for index in np.argmax(probs, axis=1)])
    return PredictionSet(
        y_true=y_true,
        y_pred=y_pred,
        probs=probs,
        classes=classes,
        files=[f"image_{index}.png" for index in range(len(y_true))],
    )


def test_perfect_predictions_have_zero_calibration_error() -> None:
    truth = np.asarray(["cat", "dog"] * 20)
    probs = np.asarray([[1.0, 0.0], [0.0, 1.0]] * 20)
    predictions = _prediction_set(truth, probs)
    summary = calibration_summary(predictions, n_bins=10)
    assert summary["ece"] == pytest.approx(0.0, abs=1e-9)
    assert summary["mce"] == pytest.approx(0.0, abs=1e-9)
    assert summary["brier"] == pytest.approx(0.0, abs=1e-9)


def test_overconfident_model_has_large_error() -> None:
    truth = np.asarray(["cat"] * 10 + ["dog"] * 10 + ["cat"] * 10 + ["dog"] * 10)
    correct = np.asarray([[0.9, 0.1], [0.1, 0.9]] * 10)
    wrong = np.asarray([[0.1, 0.9], [0.9, 0.1]] * 10)
    predictions = _prediction_set(truth, np.vstack([correct, wrong]))
    summary = calibration_summary(predictions, n_bins=10)
    assert 0.3 <= summary["ece"] <= 0.6
    assert summary["mce"] >= summary["ece"]
    assert summary["brier"] > 0.2


def test_reliability_bins_partition_every_row() -> None:
    generator = np.random.default_rng(4)
    truth = np.asarray(["cat", "dog"] * 50)
    probs = generator.dirichlet([2.0, 2.0], size=100)
    predictions = _prediction_set(truth, probs)
    table = reliability_bins(predictions.y_true, predictions.probs, predictions.classes, n_bins=8)
    assert int(table["count"].sum()) == 100
    assert len(table) == 8
    assert table["share"].sum() == pytest.approx(1.0)
    assert table.loc[table["count"] > 0, "confidence"].between(0.0, 1.0).all()


def test_metrics_stay_inside_bounds() -> None:
    generator = np.random.default_rng(9)
    truth = np.asarray(["cat", "dog", "bird"] * 40)
    probs = generator.dirichlet([1.0, 1.0, 1.0], size=120)
    ece = expected_calibration_error(truth, probs, ["cat", "dog", "bird"], n_bins=10)
    mce = maximum_calibration_error(truth, probs, ["cat", "dog", "bird"], n_bins=10)
    brier = brier_score(truth, probs, ["cat", "dog", "bird"])
    assert 0.0 <= ece <= 1.0
    assert 0.0 <= mce <= 1.0
    assert 0.0 <= brier <= 2.0
    assert ece <= mce


def test_invalid_bin_count_rejected() -> None:
    truth = np.asarray(["cat", "dog"])
    probs = np.asarray([[0.6, 0.4], [0.3, 0.7]])
    with pytest.raises(ValueError):
        reliability_bins(truth, probs, ["cat", "dog"], n_bins=0)
