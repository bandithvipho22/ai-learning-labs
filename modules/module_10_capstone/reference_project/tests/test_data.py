"""Dataset tests: synthetic layout, counts, transforms and loaders."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from labkit import make_synthetic_imagefolder
from src import data


@pytest.fixture()
def smoke_config(tmp_path: Path) -> dict:
    """A tiny synthetic configuration rooted in pytest's temporary folder."""
    return {
        "seed": 42,
        "run_name": "test",
        "data": {
            "source": "synthetic",
            "root": str(tmp_path / "dataset"),
            "classes": ["cat", "dog"],
            "per_class": 8,
            "image_size": 32,
            "synthetic_size": 48,
            "download": False,
        },
        "model": {"name": "smallcnn", "pretrained": False, "dropout": 0.0},
        "train": {
            "epochs": 1,
            "batch_size": 4,
            "lr": 0.001,
            "weight_decay": 0.0,
            "num_workers": 0,
            "augment": True,
            "output_dir": str(tmp_path / "run"),
        },
    }


def test_synthetic_dataset_has_three_splits(smoke_config: dict) -> None:
    summary = data.prepare_dataset(smoke_config)
    assert summary["source"] == "synthetic"
    assert set(summary["counts"]) == {"train", "val", "test"}
    assert set(summary["counts"]["train"]) == {"cat", "dog"}
    assert summary["counts"]["train"]["cat"] + summary["counts"]["train"]["dog"] == 10
    assert summary["counts"]["val"]["cat"] + summary["counts"]["val"]["dog"] == 2
    assert summary["counts"]["test"]["cat"] + summary["counts"]["test"]["dog"] == 4
    for split in ("train", "val", "test"):
        assert (Path(smoke_config["data"]["root"]) / split / "cat").is_dir()


def test_existing_dataset_is_reused(smoke_config: dict) -> None:
    first = data.prepare_dataset(smoke_config)
    second = data.prepare_dataset(smoke_config)
    assert first["reused"] is False
    assert second["reused"] is True
    assert second["counts"] == first["counts"]


def test_synthetic_source_never_downloads(
    smoke_config: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*args: object, **kwargs: object) -> None:
        raise AssertionError("synthetic data must not call the downloader")

    monkeypatch.setattr("src.data.prepare_pets_mini", explode)
    summary = data.prepare_dataset(smoke_config)
    assert summary["source"] == "synthetic"


def test_transforms_return_chw_float_tensor(smoke_config: dict) -> None:
    data.prepare_dataset(smoke_config)
    from PIL import Image

    image = Image.new("RGB", (48, 48), (32, 78, 121))
    tensor = data.build_transforms(32, train=False)(image)
    assert tuple(tensor.shape) == (3, 32, 32)
    assert tensor.dtype == torch.float32
    assert float(tensor.min()) < 0.0  # ImageNet normalisation can go below zero


def test_loaders_are_seeded_and_shaped(smoke_config: dict) -> None:
    data.prepare_dataset(smoke_config)
    smoke_config["train"]["augment"] = False
    built, classes = data.make_datasets(smoke_config)
    assert classes == ["cat", "dog"]
    loaders_a = data.make_loaders(built, batch_size=4, seed=42)
    images_a, labels_a = next(iter(loaders_a["train"]))
    assert tuple(images_a.shape) == (4, 3, 32, 32)
    assert labels_a.dtype == torch.int64
    assert set(labels_a.tolist()) <= {0, 1}

    loaders_b = data.make_loaders(built, batch_size=4, seed=42)
    images_b, labels_b = next(iter(loaders_b["train"]))
    assert torch.equal(labels_a, labels_b)
    assert torch.allclose(images_a, images_b)


def test_dataset_summary_totals(smoke_config: dict) -> None:
    data.prepare_dataset(smoke_config)
    summary = data.dataset_summary(smoke_config)
    assert summary["total_images"] == 16
    assert summary["totals"]["test"] == 4
    assert summary["classes"] == ["cat", "dog"]


def test_make_synthetic_imagefolder_contract(tmp_path: Path) -> None:
    result = make_synthetic_imagefolder(tmp_path / "direct", per_class=4, size=32)
    assert result["classes"] == ["cat", "dog"]
    assert (tmp_path / "direct" / "train" / "cat").is_dir()
    assert (tmp_path / "direct" / "test" / "dog").is_dir()
