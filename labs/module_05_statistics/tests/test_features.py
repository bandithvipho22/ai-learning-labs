"""Feature extraction tests on synthetic images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from imgstats.features import (
    FEATURE_COLUMNS,
    extract_features,
    image_features,
    laplacian_variance,
    load_features,
    mean_image_per_class,
    save_features,
)


def test_extract_features_schema_and_counts(synthetic_dataset: Path) -> None:
    frame = extract_features(synthetic_dataset)
    assert list(frame.columns) == ["file", "split", "label", *FEATURE_COLUMNS]
    assert len(frame) == 16
    assert set(frame["label"]) == {"cat", "dog"}
    assert set(frame["split"]) == {"train", "val", "test"}
    assert frame[FEATURE_COLUMNS].notna().all().all()


def test_brightness_matches_independent_pixel_mean(synthetic_dataset: Path) -> None:
    image_path = sorted((synthetic_dataset / "train" / "cat").glob("*.png"))[0]
    features = image_features(image_path)
    with Image.open(image_path) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=float)
    gray = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    assert features["brightness"] == pytest.approx(float(gray.mean()), rel=1e-6)
    assert features["width"] == 48
    assert features["height"] == 48
    assert features["mean_r"] == pytest.approx(float(rgb[..., 0].mean()), rel=1e-6)


def test_laplacian_variance_reacts_to_edges() -> None:
    flat = np.full((16, 16), 100.0)
    assert laplacian_variance(flat) == 0.0
    bright = flat.copy()
    bright[:, 8:] = 200.0
    assert laplacian_variance(bright) > 100.0
    assert laplacian_variance(np.zeros((2, 2))) == 0.0


def test_limit_is_deterministic_and_even(synthetic_dataset: Path) -> None:
    first = extract_features(synthetic_dataset, limit=8, seed=11)
    second = extract_features(synthetic_dataset, limit=8, seed=11)
    assert len(first) == 8
    assert first.equals(second)
    assert first["label"].value_counts().max() == 4
    assert first["label"].value_counts().min() == 4


def test_feature_csv_round_trip(synthetic_dataset: Path, tmp_path: Path) -> None:
    frame = extract_features(synthetic_dataset, limit=4)
    destination = save_features(frame, tmp_path / "nested" / "features.csv")
    assert destination.is_file()
    loaded = load_features(destination)
    assert loaded.shape == frame.shape
    assert list(loaded.columns) == list(frame.columns)


def test_mean_image_is_bounded_and_square(synthetic_dataset: Path) -> None:
    averages = mean_image_per_class(synthetic_dataset, split="train", image_size=32)
    assert set(averages) == {"cat", "dog"}
    for image in averages.values():
        assert image.shape == (32, 32, 3)
        assert 0.0 <= float(image.min()) <= float(image.max()) <= 1.0


def test_missing_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        extract_features(tmp_path / "nope")


def test_empty_dataset_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no images"):
        extract_features(empty)
