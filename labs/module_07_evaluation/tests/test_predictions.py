"""Prediction archive tests."""

from __future__ import annotations

import numpy as np
import pytest

from evaltk.predictions import (
    PredictionSet,
    degrade_predictions,
    load_predictions,
    make_synthetic_predictions,
    save_predictions,
)


def test_save_and_load_round_trip(tmp_path, synthetic_predictions) -> None:
    path = save_predictions(
        tmp_path / "nested" / "predictions.npz",
        y_true=synthetic_predictions.y_true,
        y_pred=synthetic_predictions.y_pred,
        probs=synthetic_predictions.probs,
        classes=synthetic_predictions.classes,
        files=synthetic_predictions.files,
        meta=synthetic_predictions.meta,
    )
    loaded = load_predictions(path)
    assert len(loaded) == len(synthetic_predictions)
    assert loaded.classes == synthetic_predictions.classes
    assert np.array_equal(loaded.y_true, synthetic_predictions.y_true)
    assert np.array_equal(loaded.y_pred, synthetic_predictions.y_pred)
    assert np.allclose(loaded.probs, synthetic_predictions.probs)
    assert loaded.files == synthetic_predictions.files
    assert loaded.meta["model"] == synthetic_predictions.meta["model"]


def test_synthetic_predictions_are_consistent(synthetic_predictions) -> None:
    predictions = synthetic_predictions
    assert len(predictions) == 210
    assert np.allclose(predictions.probs.sum(axis=1), 1.0)
    assert np.array_equal(
        np.asarray([predictions.classes[index] for index in np.argmax(predictions.probs, axis=1)]),
        predictions.y_pred,
    )
    accuracy = float(np.mean(predictions.y_true == predictions.y_pred))
    assert 0.7 <= accuracy <= 0.95
    confidence = predictions.confidence()
    assert np.all(confidence >= 0.3)
    assert np.all(confidence <= 1.0)
    assert predictions.correct().sum() == int(np.sum(predictions.y_true == predictions.y_pred))


def test_synthetic_predictions_are_reproducible() -> None:
    first = make_synthetic_predictions(n_per_class=10, classes=("cat", "dog"), seed=9)
    second = make_synthetic_predictions(n_per_class=10, classes=("cat", "dog"), seed=9)
    assert np.array_equal(first.probs, second.probs)
    assert np.array_equal(first.y_pred, second.y_pred)


def test_degrade_lowers_accuracy(synthetic_predictions) -> None:
    weaker = degrade_predictions(synthetic_predictions, flip_fraction=0.2, seed=4)
    assert np.array_equal(weaker.y_true, synthetic_predictions.y_true)
    assert np.array_equal(weaker.files, synthetic_predictions.files)
    assert np.mean(weaker.y_true == weaker.y_pred) < np.mean(
        synthetic_predictions.y_true == synthetic_predictions.y_pred
    )
    assert np.allclose(weaker.probs.sum(axis=1), 1.0)
    assert np.array_equal(
        np.asarray([weaker.classes[index] for index in np.argmax(weaker.probs, axis=1)]),
        weaker.y_pred,
    )
    assert weaker.meta["model"] == "Baseline (synthetic)"


def test_prediction_set_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError):
        PredictionSet(
            y_true=np.asarray(["cat", "dog"]),
            y_pred=np.asarray(["cat"]),
            probs=np.ones((2, 2)) / 2.0,
            classes=["cat", "dog"],
        )
    with pytest.raises(ValueError):
        PredictionSet(
            y_true=np.asarray(["cat", "dog"]),
            y_pred=np.asarray(["cat", "bird"]),
            probs=np.ones((2, 2)) / 2.0,
            classes=["cat", "dog"],
        )
    with pytest.raises(ValueError):
        PredictionSet(
            y_true=np.asarray(["cat"]),
            y_pred=np.asarray(["cat"]),
            probs=np.asarray([[1.4, -0.4]]),
            classes=["cat", "dog"],
        )


def test_load_without_y_pred_uses_argmax(tmp_path) -> None:
    path = tmp_path / "no_pred.npz"
    np.savez_compressed(
        path,
        y_true=np.asarray(["cat", "dog", "dog"]),
        probs=np.asarray([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]]),
        classes=np.asarray(["cat", "dog"]),
    )
    loaded = load_predictions(path)
    assert list(loaded.y_pred) == ["cat", "dog", "cat"]


def test_missing_prediction_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_predictions(tmp_path / "missing.npz")


def test_invalid_synthetic_arguments() -> None:
    with pytest.raises(ValueError):
        make_synthetic_predictions(classes=("cat",))
    with pytest.raises(ValueError):
        make_synthetic_predictions(accuracy=1.5)
    with pytest.raises(ValueError):
        degrade_predictions(make_synthetic_predictions(n_per_class=3), flip_fraction=0.0)
