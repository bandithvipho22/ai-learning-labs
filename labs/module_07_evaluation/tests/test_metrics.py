"""Metric tests against scikit-learn and the hand-worked example."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
)

from evaltk.metrics import (
    binary_counts,
    confidence_sweep,
    confusion_counts,
    majority_baseline,
    metric_summary,
    metrics_from_counts,
    most_confused_pairs,
    per_class_metrics,
    ranking_metrics,
    threshold_sweep,
)


def test_hand_worked_example_matches_handbook() -> None:
    truth = ["cat"] * 60 + ["dog"] * 140
    predicted = ["cat"] * 40 + ["dog"] * 20 + ["cat"] * 10 + ["dog"] * 130
    counts = binary_counts(truth, predicted, "cat")
    assert counts == {"tp": 40, "fp": 10, "fn": 20, "tn": 130}
    metrics = metrics_from_counts(**counts)
    assert metrics["precision"] == pytest.approx(0.80)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["f1"] == pytest.approx(2 * 0.8 * (2 / 3) / (0.8 + 2 / 3))
    assert metrics["f1"] == pytest.approx(0.727, abs=0.001)
    assert metrics["accuracy"] == pytest.approx(0.85)


def test_summary_matches_sklearn_on_random_input() -> None:
    generator = np.random.default_rng(5)
    classes = ["a", "b", "c", "d"]
    truth = generator.choice(classes, size=500, p=[0.4, 0.3, 0.2, 0.1])
    predicted = generator.choice(classes, size=500, p=[0.35, 0.3, 0.25, 0.1])
    summary = metric_summary(truth, predicted, classes)
    assert summary["accuracy"] == pytest.approx(accuracy_score(truth, predicted))
    for average in ("macro", "weighted", "micro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, predicted, labels=classes, average=average, zero_division=0
        )
        assert summary[average]["precision"] == pytest.approx(float(precision))
        assert summary[average]["recall"] == pytest.approx(float(recall))
        assert summary[average]["f1"] == pytest.approx(float(f1))
    assert summary["micro"]["f1"] == pytest.approx(summary["accuracy"])


def test_per_class_metrics_columns_and_support() -> None:
    truth = ["cat", "cat", "dog", "bird"]
    predicted = ["cat", "dog", "dog", "bird"]
    table = per_class_metrics(truth, predicted, ["cat", "dog", "bird"])
    assert list(table.columns) == ["class", "precision", "recall", "f1", "support"]
    assert int(table["support"].sum()) == 4
    assert table.loc[table["class"] == "cat", "recall"].iloc[0] == pytest.approx(0.5)


def test_confusion_matrix_rows_are_normalised() -> None:
    truth = ["cat", "cat", "dog", "dog", "dog"]
    predicted = ["cat", "dog", "dog", "dog", "cat"]
    raw = confusion_counts(truth, predicted, ["cat", "dog"])
    assert raw.shape == (2, 2)
    assert raw.sum() == 5
    normalised = confusion_counts(truth, predicted, ["cat", "dog"], normalize="true")
    assert np.allclose(normalised.sum(axis=1), 1.0)


def test_most_confused_pairs_are_ranked() -> None:
    truth = ["a"] * 10 + ["b"] * 10 + ["c"] * 10
    predicted = ["b"] * 5 + ["a"] * 5 + ["c"] * 6 + ["a"] * 4 + ["b"] * 7 + ["a"] * 3
    pairs = most_confused_pairs(truth, predicted, ["a", "b", "c"], top=3)
    assert len(pairs) == 3
    assert pairs[0]["count"] >= pairs[1]["count"] >= pairs[2]["count"]
    assert all(item["actual"] != item["predicted"] for item in pairs)


def test_majority_baseline_is_class_share() -> None:
    truth = ["cat"] * 70 + ["dog"] * 30
    predicted = ["cat"] * 55 + ["dog"] * 45
    baseline = majority_baseline(truth, predicted, ["cat", "dog"])
    assert baseline["class"] == "cat"
    assert baseline["accuracy"] == pytest.approx(0.7)
    assert baseline["macro_f1"] < 0.7


def test_threshold_sweep_counts_and_metrics() -> None:
    generator = np.random.default_rng(2)
    truth = generator.integers(0, 2, 200)
    probabilities = np.clip(truth * 0.4 + generator.random(200) * 0.6, 0.0, 1.0)
    table = threshold_sweep(truth, probabilities)
    assert len(table) == 19
    row = table.loc[np.isclose(table["threshold"], 0.5)].iloc[0]
    expected = metrics_from_counts(int(row["tp"]), int(row["fp"]), int(row["fn"]), int(row["tn"]))
    assert row["precision"] == pytest.approx(expected["precision"])
    assert row["recall"] == pytest.approx(expected["recall"])
    assert table["predicted_positive"].iloc[0] >= table["predicted_positive"].iloc[-1]


def test_confidence_sweep_reduces_coverage() -> None:
    confidence = np.linspace(0.3, 0.99, 100)
    correct = (confidence > 0.6).astype(int)
    table = confidence_sweep(confidence, correct)
    assert table["coverage"].iloc[0] == pytest.approx(1.0)
    assert table["coverage"].is_monotonic_decreasing
    assert table["accuracy"].dropna().iloc[-1] == pytest.approx(1.0)


def test_ranking_metrics_perfect_and_bounds() -> None:
    classes = ["cat", "dog", "bird"]
    truth = np.asarray(classes * 10)
    probs = np.eye(3)[np.asarray([classes.index(value) for value in truth])]
    perfect = ranking_metrics(truth, probs, classes)
    assert perfect["roc_auc"] == pytest.approx(1.0)
    assert perfect["average_precision"] == pytest.approx(1.0)
    noisy = np.full((30, 3), 1 / 3)
    uninformative = ranking_metrics(truth, noisy, classes)
    assert uninformative["roc_auc"] == pytest.approx(0.5)
    assert 0.0 <= uninformative["average_precision"] <= 1.0


def test_binary_ranking_metrics() -> None:
    truth = np.asarray(["cat", "dog"] * 20)
    probs = np.asarray([[0.8, 0.2], [0.1, 0.9]] * 20)
    result = ranking_metrics(truth, probs, ["cat", "dog"])
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["per_class"]["cat"] == pytest.approx(1.0)
    assert result["per_class"]["dog"] == pytest.approx(1.0)


def test_metric_validation_errors() -> None:
    with pytest.raises(ValueError):
        metric_summary(["cat"], ["cat"])
    with pytest.raises(ValueError):
        metric_summary(["cat", "dog"], ["cat", "bird"], ["cat", "dog"])
    with pytest.raises(ValueError):
        metrics_from_counts(-1, 0, 0, 0)
    with pytest.raises(ValueError):
        confusion_counts(["cat", "dog"], ["cat", "dog"], ["cat", "dog"], normalize="pred")
    with pytest.raises(ValueError):
        threshold_sweep([0, 1], [0.2])
