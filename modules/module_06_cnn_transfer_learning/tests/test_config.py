"""Configuration loading and validation tests (no network, no training)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from cnnlab.config import (
    ConfigError,
    load_config,
    parse_config,
    smoke_override,
    with_overrides,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_all_shipped_configs_are_valid() -> None:
    files = sorted(CONFIGS.glob("*.yaml"))
    assert len(files) == 5
    for path in files:
        config = load_config(path)
        assert config.run_name
        assert config.model.name in ("small_cnn", "resnet18", "mobilenet_v3_small")


def test_smoke_config_never_downloads() -> None:
    config = load_config(CONFIGS / "smoke.yaml")
    assert config.data.source == "synthetic"
    assert config.data.download is False
    assert config.model.pretrained is False
    assert config.train.max_steps == 2


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    bad = {
        "run_name": "bad",
        "data": {"source": "synthetic"},
        "model": {"name": "small_cnn"},
        "train": {"learning_rate": 0.1},
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown key"):
        load_config(path)


def test_broken_yaml_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text("run_name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("train", "optimizer", "lbfgs"),
        ("train", "epochs", 0),
        ("train", "lr", -1.0),
        ("train", "label_smoothing", 1.0),
        ("train", "scheduler", "magic"),
        ("data", "source", "imagenet"),
        ("data", "image_size", 8),
        ("data", "val_fraction", 0.95),
        ("model", "name", "vgg"),
        ("model", "dropout", 1.0),
        ("model", "base_channels", 2),
    ],
)
def test_bad_values_are_rejected(section: str, key: str, value: object) -> None:
    raw = {
        "run_name": "test",
        "data": {"source": "synthetic"},
        "model": {"name": "small_cnn"},
        "train": {},
    }
    raw[section][key] = value
    with pytest.raises(ConfigError):
        parse_config(raw)


def test_exclusive_freeze_flags() -> None:
    raw = {
        "run_name": "test",
        "model": {
            "name": "resnet18",
            "pretrained": True,
            "freeze_backbone": True,
            "unfreeze_layer4": True,
        },
    }
    with pytest.raises(ConfigError, match="exclusive"):
        parse_config(raw)


def test_run_name_must_agree() -> None:
    raw = {"run_name": "a", "train": {"run_name": "b"}}
    with pytest.raises(ConfigError, match="disagree"):
        parse_config(raw)


def test_smoke_override_is_tiny_and_cpu_friendly() -> None:
    base = load_config(CONFIGS / "resnet18_finetune.yaml")
    smoke = smoke_override(base)
    assert smoke.data.source == "synthetic"
    assert smoke.data.image_size == 32
    assert smoke.model.name == "small_cnn"
    assert smoke.model.pretrained is False
    assert smoke.train.epochs == 1
    assert smoke.train.max_steps == 2
    assert smoke.train.amp is False


def test_overrides_do_not_mutate_original() -> None:
    base = load_config(CONFIGS / "small_cnn.yaml")
    changed = with_overrides(base, epochs=2, image_size=96, run_name="quick")
    assert base.train.epochs == 15
    assert base.data.image_size == 160
    assert changed.train.epochs == 2
    assert changed.data.image_size == 96
    assert changed.train.run_name == "quick"
