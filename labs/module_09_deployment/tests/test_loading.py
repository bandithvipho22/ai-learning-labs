import json
import shutil
from pathlib import Path

import pytest
import torch

from serving.loading import (
    REQUIRED_META_KEYS,
    build_model,
    load_meta,
    load_model,
    validate_meta,
)
from serving.predictor import Predictor


def test_metadata_contract(model_dir: Path) -> None:
    meta = load_meta(model_dir)
    for key in REQUIRED_META_KEYS:
        assert key in meta
    assert meta["classes"] == ["cat", "dog"]
    assert meta["image_size"] == 64
    assert len(meta["mean"]) == len(meta["std"]) == 3


def test_validate_meta_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="missing"):
        validate_meta({"classes": ["a"]})
    with pytest.raises(ValueError, match="unique"):
        validate_meta(
            {
                "classes": ["a", "a"],
                "image_size": 64,
                "mean": [0, 0, 0],
                "std": [1, 1, 1],
                "architecture": "small_cnn",
                "version": "1",
            }
        )
    with pytest.raises(ValueError, match="architecture"):
        validate_meta(
            {
                "classes": ["a"],
                "image_size": 64,
                "mean": [0, 0, 0],
                "std": [1, 1, 1],
                "architecture": "magic",
                "version": "1",
            }
        )


def test_unknown_architecture_rejected() -> None:
    with pytest.raises(ValueError):
        build_model("not-a-model", 2)


def test_weights_load_with_weights_only(model_dir: Path) -> None:
    state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    assert isinstance(state, dict)
    assert any(key.endswith("classifier.2.weight") for key in state)


def test_reloaded_model_matches_in_memory(model_dir: Path) -> None:
    model, meta, _ = load_model(model_dir)
    image = torch.randn(2, 3, meta["image_size"], meta["image_size"])
    model.eval()
    with torch.inference_mode():
        first = model(image)
        second = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(second)
        model.eval()
        second_logits = model(image)
    assert torch.allclose(first, second_logits, atol=1e-7)


def test_predictor_round_trip_is_identical(model_dir: Path) -> None:
    from labkit.data import make_synthetic_image

    image = make_synthetic_image(size=64, class_index=1, seed=2)
    first = Predictor.from_model_dir(model_dir).predict_one(image)
    second = Predictor.from_model_dir(model_dir).predict_one(image)
    assert first["label"] == second["label"]
    assert first["probabilities"] == second["probabilities"]
    assert abs(sum(first["probabilities"].values()) - 1.0) < 1e-5


def test_metadata_mismatch_is_explained(tmp_path: Path, model_dir: Path) -> None:
    broken = tmp_path / "broken"
    shutil.copytree(model_dir, broken)
    meta = json.loads((broken / "model_meta.json").read_text(encoding="utf-8"))
    meta["classes"] = ["cat", "dog", "bird"]
    (broken / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match architecture"):
        load_model(broken)


def test_missing_files_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_meta(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path)
