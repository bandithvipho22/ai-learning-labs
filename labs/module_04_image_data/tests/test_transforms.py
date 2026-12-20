"""Transform tests: shapes, dtypes, ranges, mean/std and batch reports."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from imgprep.build import build_synthetic
from imgprep.io import load_rgb
from imgprep.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    augmentation_gallery,
    batch_report,
    compute_mean_std,
    denormalize,
    eval_transforms,
    normalisation_histograms,
    resize_strategies,
    train_transforms,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def test_train_and_eval_shapes_and_dtype(tmp_path: Path) -> None:
    """Both pipelines return float32 CHW tensors at the requested size."""
    from labkit.data import make_synthetic_image

    image = make_synthetic_image(size=80, class_index=0, seed=1)
    for pipeline in (train_transforms(64), eval_transforms(64)):
        tensor = pipeline(image)
        assert tuple(tensor.shape) == (3, 64, 64)
        assert tensor.dtype == torch.float32


def test_eval_transform_is_deterministic(tmp_path: Path) -> None:
    """Validation and test must not change between calls."""
    from labkit.data import make_synthetic_image

    image = make_synthetic_image(size=72, class_index=1, seed=2)
    pipeline = eval_transforms(48)
    first = pipeline(image)
    second = pipeline(image)
    assert torch.allclose(first, second)


def test_normalised_range_is_sane(tmp_path: Path) -> None:
    """Normalisation should not explode values; the ImageNet range is about -3..3."""
    from labkit.data import make_synthetic_image

    tensor = eval_transforms(64)(make_synthetic_image(size=64, class_index=2, seed=3))
    assert float(tensor.min()) > -4.0
    assert float(tensor.max()) < 4.0


def test_compute_mean_std_uses_paths(tmp_path: Path) -> None:
    """Statistics are per channel, in 0..1, and differ from ImageNet on synthetic data."""
    from labkit.data import make_synthetic_image

    paths = []
    for index in range(6):
        path = tmp_path / f"img_{index}.png"
        make_synthetic_image(size=48, class_index=index % 3, seed=index).save(path)
        paths.append(path)
    mean, std = compute_mean_std(paths, image_size=32)
    assert len(mean) == len(std) == 3
    assert all(0.0 <= value <= 1.0 for value in mean)
    assert all(value > 0.0 for value in std)
    assert mean != list(IMAGENET_MEAN)
    with pytest.raises(ValueError):
        compute_mean_std([])


def test_denormalize_round_trip() -> None:
    """Undoing Normalize returns the original pixels."""
    values = torch.rand(3, 8, 8)
    normalised = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)(values)
    restored = denormalize(normalised, IMAGENET_MEAN, IMAGENET_STD)
    assert torch.allclose(restored, values, atol=1e-6)


def test_batch_report_shape_and_range(tmp_path: Path) -> None:
    """One DataLoader batch is (N, 3, H, W) float with a printed range."""
    root = tmp_path / "dataset"
    build_synthetic(root, per_class=6, size=48, seed=6)
    dataset = datasets.ImageFolder(root / "raw", transform=eval_transforms(32))
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    report = batch_report(loader)
    assert report["shape"] == [4, 3, 32, 32]
    assert report["dtype"] == "torch.float32"
    assert report["batch_size"] == 4
    assert report["min"] <= report["max"]
    assert len(report["mean"]) == 3


def test_figure_helpers_write_files(tmp_path: Path) -> None:
    """The three teaching figures are real PNG files."""
    from labkit.data import make_synthetic_image

    image = make_synthetic_image(size=64, class_index=0, seed=8)
    gallery = augmentation_gallery(image, tmp_path / "gallery.png")
    resize = resize_strategies(image, 48, tmp_path / "resize.png")
    hist = normalisation_histograms(image, tmp_path / "hist.png")
    for path in (gallery, resize, hist):
        assert path.exists()
        assert path.stat().st_size > 10_000
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert resize_strategies(image, 48, tmp_path / "resize2.png").exists()
    assert load_rgb(gallery).size[0] > 0


def test_resize_strategies_handles_rectangular_image(tmp_path: Path) -> None:
    """Non-square images resize and pad cleanly without negative padding errors."""
    from PIL import Image

    rect = Image.new("RGB", (120, 60), (40, 120, 200))
    out = resize_strategies(rect, 64, tmp_path / "rect_resize.png")
    assert out.exists()
