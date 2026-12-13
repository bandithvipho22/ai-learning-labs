"""Shared fixtures for the Module 5 tests. All images are synthetic."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from labkit import make_synthetic_imagefolder  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small two-class ImageFolder dataset with train, val and test splits."""
    root = tmp_path_factory.mktemp("images") / "pets"
    make_synthetic_imagefolder(
        root,
        classes=("cat", "dog"),
        per_class=8,
        size=48,
        splits=(0.7, 0.15, 0.15),
        seed=5,
    )
    return root


@pytest.fixture()
def feature_frame() -> pd.DataFrame:
    """A hand-built feature table with known descriptive statistics."""
    rows = []
    cat_brightness = [100.0, 102.0, 98.0, 101.0, 99.0, 100.0]
    dog_brightness = [140.0, 142.0]
    for index, value in enumerate(cat_brightness):
        rows.append(
            {
                "file": f"train/cat/cat_{index}.png",
                "split": "train",
                "label": "cat",
                "width": 64.0,
                "height": 64.0,
                "brightness": value,
                "sharpness": 200.0 + index,
                "mean_r": value,
                "mean_g": value,
                "mean_b": value,
            }
        )
    for index, value in enumerate(dog_brightness):
        rows.append(
            {
                "file": f"train/dog/dog_{index}.png",
                "split": "train",
                "label": "dog",
                "width": 64.0,
                "height": 64.0,
                "brightness": value,
                "sharpness": 150.0 + index,
                "mean_r": value,
                "mean_g": value,
                "mean_b": value,
            }
        )
    return pd.DataFrame(rows)
