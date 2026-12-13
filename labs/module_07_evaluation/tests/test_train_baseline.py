"""The synthetic baseline path is fast, offline and produces a valid archive."""

from __future__ import annotations

import json
from pathlib import Path

from evaltk.predictions import load_predictions
from evaltk.train_baseline import main


def test_train_baseline_smoke_writes_predictions(tmp_path: Path) -> None:
    out = tmp_path / "baseline"
    assert main(["--smoke", "--out", str(out), "--seed", "5"]) == 0
    predictions = load_predictions(out / "predictions.npz")
    assert len(predictions) == 80
    assert predictions.classes == ["cat", "dog"]
    assert 0.6 <= float((predictions.y_true == predictions.y_pred).mean()) <= 0.95
    summary = json.loads((out / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["metrics"]["test_accuracy"] > 0.0
    assert summary["config"]["smoke"] is True
