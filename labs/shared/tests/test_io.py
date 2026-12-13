"""Tests for JSON, YAML and run summary helpers."""

from pathlib import Path

import pytest
import yaml
from labkit.io import load_json, load_yaml, save_json, utc_timestamp, write_run_summary


def test_save_and_load_json(tmp_path: Path):
    path = save_json(tmp_path / "nested" / "data.json", {"a": 1, "b": [2, 3]})
    assert path.exists()
    assert load_json(path) == {"a": 1, "b": [2, 3]}


def test_load_yaml_requires_mapping(tmp_path: Path):
    good = tmp_path / "good.yaml"
    good.write_text("learning_rate: 0.001\nepochs: 3\n", encoding="utf-8")
    assert load_yaml(good)["epochs"] == 3

    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_yaml(bad)


def test_load_yaml_empty_file(tmp_path: Path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_yaml(empty) == {}


def test_timestamp_is_iso_utc():
    stamp = utc_timestamp()
    assert stamp.endswith("Z")
    assert "T" in stamp


def test_run_summary_has_contract_fields(tmp_path: Path):
    path = write_run_summary(
        tmp_path / "run",
        device="cpu",
        batch_size=32,
        image_size=224,
        epochs=2,
        seconds=1.5,
        metrics={"val_accuracy": 0.5},
    )
    data = load_json(path)
    for key in (
        "created_utc",
        "device",
        "gpu_name",
        "peak_memory_gb",
        "batch_size",
        "image_size",
        "epochs",
        "seconds",
        "metrics",
        "git_commit",
    ):
        assert key in data
    assert data["metrics"]["val_accuracy"] == 0.5


def test_yaml_round_trip(tmp_path: Path):
    source = tmp_path / "config.yaml"
    source.write_text(yaml.safe_dump({"model": {"name": "cnn"}}), encoding="utf-8")
    assert load_yaml(source)["model"]["name"] == "cnn"
