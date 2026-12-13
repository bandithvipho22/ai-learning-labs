"""Synthetic data pipeline tests. They never touch the internet."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from cnnlab.config import DataConfig
from cnnlab.data import build_datasets, make_loaders, resolve_num_workers


def test_synthetic_bundle_has_three_splits(tmp_path: Path) -> None:
    config = DataConfig(
        source="synthetic",
        root=str(tmp_path / "images"),
        classes=["cat", "dog", "bird"],
        per_class=9,
        image_size=32,
        num_workers=0,
    )
    bundle = build_datasets(config, model_name="small_cnn", pretrained=False)
    assert bundle.class_names == ["bird", "cat", "dog"]
    assert bundle.num_classes == 3
    assert len(bundle.train) > 0
    assert len(bundle.val) > 0
    assert len(bundle.test) > 0
    for split in ("train", "val", "test"):
        for class_name in bundle.class_names:
            assert (Path(config.root) / split / class_name).is_dir()


def test_loaders_return_normalised_batches(tmp_path: Path) -> None:
    config = DataConfig(
        source="synthetic",
        root=str(tmp_path / "images"),
        classes=["cat", "dog"],
        per_class=8,
        image_size=32,
        num_workers=0,
    )
    bundle = build_datasets(config, model_name="small_cnn", pretrained=False)
    loaders = make_loaders(bundle, batch_size=4, num_workers=0)
    images, labels = next(iter(loaders["train"]))
    assert images.shape[1:] == (3, 32, 32)
    assert images.dtype.is_floating_point
    assert labels.dtype == torch.int64
    assert labels.min() >= 0 and labels.max() < 2


def test_windows_defaults_to_zero_workers(monkeypatch) -> None:
    config = DataConfig(source="synthetic", num_workers=None)
    monkeypatch.setattr(sys, "platform", "win32")
    assert resolve_num_workers(config) == 0
    override = DataConfig(source="synthetic", num_workers=3)
    assert resolve_num_workers(override) == 3
