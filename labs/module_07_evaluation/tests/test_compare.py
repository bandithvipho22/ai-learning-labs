"""Bootstrap intervals, paired comparison and McNemar tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from evaltk.compare import (
    accuracy_ci,
    bootstrap_ci,
    comparison_table,
    macro_f1_ci,
    mcnemar_test,
    paired_bootstrap,
)
from evaltk.predictions import PredictionSet


def _from_flags(flags: np.ndarray, model_name: str = "model") -> PredictionSet:
    rows = len(flags)
    probs = np.zeros((rows, 2), dtype=float)
    predicted = []
    for index, flag in enumerate(flags):
        if flag:
            probs[index] = [0.9, 0.1]
            predicted.append("cat")
        else:
            probs[index] = [0.1, 0.9]
            predicted.append("dog")
    return PredictionSet(
        y_true=np.asarray(["cat"] * rows),
        y_pred=np.asarray(predicted),
        probs=probs,
        classes=["cat", "dog"],
        files=[f"row_{index}.png" for index in range(rows)],
        meta={"model": model_name},
    )


def test_bootstrap_interval_contains_estimate() -> None:
    generator = np.random.default_rng(3)
    flags = (generator.random(200) < 0.8).astype(int)
    result = bootstrap_ci(flags, n_boot=500, seed=1)
    assert result["estimate"] == pytest.approx(flags.mean())
    assert result["lo"] <= result["estimate"] <= result["hi"]
    assert result["lo"] < result["hi"]


def test_bootstrap_interval_narrows_with_more_rows() -> None:
    generator = np.random.default_rng(8)
    small = (generator.random(50) < 0.8).astype(int)
    large = (generator.random(800) < 0.8).astype(int)
    narrow = bootstrap_ci(large, n_boot=400, seed=2)
    wide = bootstrap_ci(small, n_boot=400, seed=2)
    assert (narrow["hi"] - narrow["lo"]) < (wide["hi"] - wide["lo"])


def test_accuracy_and_macro_f1_intervals(synthetic_predictions) -> None:
    accuracy = accuracy_ci(synthetic_predictions, n_boot=300, seed=1)
    macro = macro_f1_ci(synthetic_predictions, n_boot=200, seed=1)
    observed = float(np.mean(synthetic_predictions.y_true == synthetic_predictions.y_pred))
    assert accuracy["estimate"] == pytest.approx(observed)
    assert accuracy["lo"] <= observed <= accuracy["hi"]
    assert 0.0 <= macro["lo"] <= macro["estimate"] <= macro["hi"] <= 1.0


def test_paired_bootstrap_identical_models(synthetic_predictions) -> None:
    result = paired_bootstrap(synthetic_predictions, synthetic_predictions, n_boot=200, seed=1)
    assert result["difference"] == pytest.approx(0.0)
    assert result["lo"] == pytest.approx(0.0)
    assert result["hi"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(1.0)
    assert "could be luck" in result["conclusion"]


def test_paired_bootstrap_detects_weaker_model(synthetic_predictions, weaker_predictions) -> None:
    result = paired_bootstrap(
        synthetic_predictions, weaker_predictions, metric="accuracy", n_boot=500, seed=1
    )
    assert result["score_a"] > result["score_b"]
    assert result["difference"] > 0
    assert result["lo"] > 0
    assert result["p_value"] < 0.05
    assert result["conclusion"].startswith("Model A")
    macro = paired_bootstrap(
        synthetic_predictions, weaker_predictions, metric="macro_f1", n_boot=200, seed=1
    )
    assert macro["difference"] > 0


def test_paired_bootstrap_rejects_different_test_sets(synthetic_predictions) -> None:
    other = PredictionSet(
        y_true=np.roll(synthetic_predictions.y_true, 1),
        y_pred=synthetic_predictions.y_pred,
        probs=synthetic_predictions.probs,
        classes=synthetic_predictions.classes,
        files=synthetic_predictions.files,
    )
    with pytest.raises(ValueError):
        paired_bootstrap(synthetic_predictions, other, n_boot=100)


def test_mcnemar_chi_square_path() -> None:
    flags_a = np.ones(200, dtype=int)
    flags_b = np.ones(200, dtype=int)
    flags_a[20:40] = 1
    flags_b[20:40] = 0
    flags_a[40:45] = 0
    flags_b[40:45] = 1
    result = mcnemar_test(_from_flags(flags_a, "a"), _from_flags(flags_b, "b"))
    discordant = 20 + 5
    expected = (abs(20 - 5) - 1) ** 2 / discordant
    assert result["method"].startswith("chi-square")
    assert result["b"] == 20
    assert result["c"] == 5
    assert result["statistic"] == pytest.approx(expected)
    assert result["p_value"] == pytest.approx(float(stats.chi2.sf(expected, df=1)))


def test_mcnemar_exact_path() -> None:
    flags_a = np.ones(50, dtype=int)
    flags_b = np.ones(50, dtype=int)
    flags_b[:8] = 0
    flags_a[8:10] = 0
    result = mcnemar_test(_from_flags(flags_a, "a"), _from_flags(flags_b, "b"))
    assert result["method"] == "exact binomial"
    assert result["p_value"] == pytest.approx(float(stats.binomtest(8, 10, 0.5).pvalue))


def test_mcnemar_identical_models() -> None:
    flags = np.asarray([1, 1, 0, 1, 0, 0, 1])
    result = mcnemar_test(_from_flags(flags), _from_flags(flags))
    assert result["b"] == 0
    assert result["c"] == 0
    assert result["p_value"] == 1.0
    assert result["method"] == "none"


def test_comparison_table_contains_cost_columns(synthetic_predictions, weaker_predictions) -> None:
    table = comparison_table(
        [
            {"name": "strong", "predictions": synthetic_predictions},
            {"name": "weak", "predictions": weaker_predictions},
        ],
        n_boot=150,
        seed=2,
    )
    assert list(table["model"]) == ["strong", "weak"]
    for column in (
        "accuracy",
        "accuracy_lo",
        "accuracy_hi",
        "macro_f1",
        "macro_f1_lo",
        "macro_f1_hi",
        "parameters",
        "ms_per_image",
        "size_mb",
    ):
        assert column in table.columns
    assert (table["accuracy_hi"] >= table["accuracy"]).all()
    assert (table["accuracy"] >= table["accuracy_lo"]).all()


def test_bootstrap_argument_validation() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([], n_boot=100)
    with pytest.raises(ValueError):
        bootstrap_ci([1, 0], n_boot=10)
