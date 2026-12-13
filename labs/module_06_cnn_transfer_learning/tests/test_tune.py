"""Tuning utilities: sampling, diagnosis cases and trial configuration."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from cnnlab.config import load_config
from cnnlab.tune import (
    diagnose_learning_curve,
    load_history,
    sample_trial,
    trial_config,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_diagnosis_underfitting() -> None:
    result = diagnose_learning_curve([2.30, 2.28, 2.27, 2.26], [2.31, 2.30, 2.29, 2.28])
    assert result.label == "underfitting"
    assert "learning rate" in result.advice.lower()


def test_diagnosis_overfitting() -> None:
    result = diagnose_learning_curve([0.50, 0.20, 0.08, 0.02], [0.55, 0.45, 0.62, 0.85])
    assert result.label == "overfitting"
    assert "augmentation" in result.advice.lower()


def test_diagnosis_overfitting_large_gap() -> None:
    result = diagnose_learning_curve([0.9, 0.3, 0.1], [1.0, 0.7, 0.6])
    assert result.label == "overfitting"


def test_diagnosis_healthy() -> None:
    result = diagnose_learning_curve([0.90, 0.50, 0.30], [0.92, 0.53, 0.34])
    assert result.label == "healthy"
    assert "test set" in result.advice.lower()


def test_diagnosis_rejects_short_or_mismatched_curves() -> None:
    with pytest.raises(ValueError):
        diagnose_learning_curve([1.0], [1.0])
    with pytest.raises(ValueError):
        diagnose_learning_curve([1.0, 0.9], [1.0])


def test_sample_trial_stays_in_documented_ranges() -> None:
    rng = random.Random(0)
    for index in range(1, 40):
        trial = sample_trial(index, rng)
        assert 1e-4 <= trial.lr <= 1e-2
        assert trial.batch_size in (16, 32)
        assert trial.dropout in (0.0, 0.2, 0.3, 0.5)
        assert 1e-6 <= trial.weight_decay <= 1e-2


def test_trial_config_only_changes_search_space() -> None:
    base = load_config(CONFIGS / "small_cnn.yaml")
    trial = sample_trial(1, random.Random(1))
    config = trial_config(base, trial)
    assert config.train.lr == trial.lr
    assert config.train.batch_size == trial.batch_size
    assert config.model.dropout == trial.dropout
    assert config.data == base.data
    assert config.train.run_name == "trial_01"


def test_load_history_round_trip(tmp_path) -> None:
    path = tmp_path / "history.csv"
    path.write_text(
        "epoch,train_loss,train_accuracy,val_loss,val_accuracy,lr,train_seconds,val_seconds\n"
        "1,0.9,0.6,1.0,0.55,0.001,1.0,0.2\n"
        "2,0.5,0.8,0.6,0.75,0.001,1.0,0.2\n",
        encoding="utf-8",
    )
    history = load_history(path)
    assert len(history) == 2
    assert history[-1]["val_accuracy"] == 0.75
