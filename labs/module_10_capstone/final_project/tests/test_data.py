"""Dataset tests using real Oxford-IIIT Pet images."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
from PIL import Image
from src import data
from src.utils import project_path

SOURCE_DATASET = project_path("data", "pets_mini")


@pytest.fixture()
def real_config(tmp_path: Path) -> dict:
    """Copy a few real photos (or generate fallback images in CI) into a temp split."""
    root = tmp_path / "dataset"
    has_real = (SOURCE_DATASET / "train").is_dir()
    for split, per_class in (("train", 2), ("val", 1), ("test", 1)):
        for index, label in enumerate(("cat", "dog")):
            target = root / split / label
            target.mkdir(parents=True)
            if has_real:
                source = SOURCE_DATASET / split / label
                for path in sorted(source.iterdir())[:per_class]:
                    if path.is_file():
                        shutil.copy2(path, target / path.name)
            else:
                for sample in range(per_class):
                    color = (180 - index * 80, 90 + sample * 20, 60 + index * 100)
                    Image.new("RGB", (48, 48), color=color).save(
                        target / f"{label}_{sample}.jpg", format="JPEG"
                    )
    return {
        "seed": 42,
        "run_name": "test",
        "data": {
            "source": "pets_mini",
            "root": str(root),
            "classes": ["cat", "dog"],
            "per_class": 2,
            "image_size": 32,
            "download": False,
        },
        "model": {"name": "smallcnn", "pretrained": False, "dropout": 0.0},
        "train": {
            "epochs": 1,
            "batch_size": 2,
            "lr": 0.001,
            "weight_decay": 0.0,
            "num_workers": 0,
            "augment": True,
            "output_dir": str(tmp_path / "run"),
        },
    }


def test_real_dataset_has_three_splits(real_config: dict) -> None:
    summary = data.prepare_dataset(real_config)
    assert summary["source"] == "pets_mini"
    assert set(summary["counts"]) == {"train", "val", "test"}
    assert set(summary["counts"]["train"]) == {"cat", "dog"}
    assert summary["counts"]["train"]["cat"] == 2
    assert summary["counts"]["val"]["cat"] == 1
    assert summary["counts"]["test"]["dog"] == 1
    for split in ("train", "val", "test"):
        assert (Path(real_config["data"]["root"]) / split / "cat").is_dir()


def test_existing_dataset_is_reused(real_config: dict) -> None:
    first = data.prepare_dataset(real_config)
    second = data.prepare_dataset(real_config)
    assert first["reused"] is True
    assert second["reused"] is True
    assert second["counts"] == first["counts"]


def test_unknown_source_is_rejected(real_config: dict) -> None:
    real_config["data"]["source"] = "unknown"
    with pytest.raises(ValueError, match="Unknown data.source"):
        data.prepare_dataset(real_config)


def test_transforms_return_chw_float_tensor(real_config: dict) -> None:
    data.prepare_dataset(real_config)
    image_path = next((Path(real_config["data"]["root"]) / "test" / "cat").iterdir())
    with Image.open(image_path) as image:
        tensor = data.build_transforms(32, train=False)(image.convert("RGB"))
    assert tuple(tensor.shape) == (3, 32, 32)
    assert tensor.dtype == torch.float32
    assert float(tensor.min()) < 0.0


def test_loaders_are_seeded_and_shaped(real_config: dict) -> None:
    data.prepare_dataset(real_config)
    real_config["train"]["augment"] = False
    built, classes = data.make_datasets(real_config)
    assert classes == ["cat", "dog"]
    loaders_a = data.make_loaders(built, batch_size=2, seed=42)
    images_a, labels_a = next(iter(loaders_a["train"]))
    assert tuple(images_a.shape) == (2, 3, 32, 32)
    assert labels_a.dtype == torch.int64
    assert set(labels_a.tolist()) <= {0, 1}

    loaders_b = data.make_loaders(built, batch_size=2, seed=42)
    images_b, labels_b = next(iter(loaders_b["train"]))
    assert torch.equal(labels_a, labels_b)
    assert torch.allclose(images_a, images_b)


def test_dataset_summary_totals(real_config: dict) -> None:
    data.prepare_dataset(real_config)
    summary = data.dataset_summary(real_config)
    assert summary["total_images"] == 8
    assert summary["totals"]["test"] == 2
    assert summary["classes"] == ["cat", "dog"]
