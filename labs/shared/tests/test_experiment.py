"""Tests for labkit.experiment: unique folders, config/metrics files, run listing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from labkit.experiment import ExperimentRun, latest_run, list_runs, load_run, runs_table


@dataclass
class _Config:
    epochs: int = 2
    lr: float = 0.01


def test_create_writes_standard_layout(tmp_path: Path) -> None:
    run = ExperimentRun.create(tmp_path / "lab", config=_Config(), tag="unit", console=False)
    run.log("hello %d", 1)
    run.save_metrics({"val_accuracy": 0.5})
    run.save_metrics({"val_loss": 1.2})
    figure = run.figure_path("curve.png")
    run.close()

    assert run.path.name.startswith("experiment_") and run.path.name.endswith("_unit")
    config = json.loads((run.path / "config.json").read_text(encoding="utf-8"))
    assert config["config"] == {"epochs": 2, "lr": 0.01}
    assert "device" in config["environment"]
    metrics = json.loads((run.path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics == {"val_accuracy": 0.5, "val_loss": 1.2}
    assert "hello 1" in (run.path / "training.log").read_text(encoding="utf-8")
    assert figure.parent == run.path / "figures" and figure.parent.is_dir()
    assert (tmp_path / "lab" / "latest.txt").read_text(encoding="utf-8").strip() == run.path.name


def test_runs_never_overwrite_each_other(tmp_path: Path) -> None:
    first = ExperimentRun.create(tmp_path, console=False)
    second = ExperimentRun.create(tmp_path, console=False)
    first.close()
    second.close()
    assert first.path != second.path
    assert list_runs(tmp_path) == sorted([first.path, second.path])
    assert latest_run(tmp_path) == max(first.path, second.path)


def test_at_uses_explicit_folder_without_latest_pointer(tmp_path: Path) -> None:
    with ExperimentRun.at(tmp_path / "fixed", config={"a": 1}, console=False) as run:
        run.save_metrics({"x": 1})
    assert run.path == tmp_path / "fixed"
    assert not (tmp_path / "latest.txt").exists()


def test_runs_table_flattens_config_and_metrics(tmp_path: Path) -> None:
    with ExperimentRun.create(tmp_path, config=_Config(epochs=3), console=False) as run:
        run.save_metrics({"val_accuracy": 0.9, "per_model": {"cnn": 0.8}, "history": [1, 2]})
    rows = runs_table(tmp_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["epochs"] == 3
    assert row["metric.val_accuracy"] == 0.9
    assert row["metric.per_model.cnn"] == 0.8
    assert "metric.history" not in row  # lists are skipped
    assert load_run(run.path)["metrics"]["val_accuracy"] == 0.9


def test_bad_config_type_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        ExperimentRun.create(tmp_path, config=[1, 2], console=False)
