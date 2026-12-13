"""Quality tests: known dark, blurry, tiny and stretched images."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from imgprep.quality import (
    QualityThresholds,
    analyse_image,
    contact_sheet,
    flag_counts,
    laplacian_variance,
    quality_histograms,
    quality_table,
    save_quality_csv,
    suspicious_images,
)
from PIL import Image


def _save(image: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def test_laplacian_variance_separates_flat_and_noisy() -> None:
    """A constant image has zero detail; noise has a lot."""
    flat = np.full((32, 32), 128.0)
    assert laplacian_variance(flat) == 0.0
    rng = np.random.default_rng(0)
    noisy = rng.normal(128, 30, size=(32, 32))
    assert laplacian_variance(noisy) > 100


def test_dark_image_is_flagged(tmp_path: Path) -> None:
    """Mean brightness below the threshold raises too_dark."""
    path = _save(Image.new("RGB", (64, 64), (5, 5, 5)), tmp_path / "dark.png")
    row = analyse_image(path)
    assert "too_dark" in row["flags"]
    assert not row["ok"]


def test_uniform_image_is_blurry(tmp_path: Path) -> None:
    """A flat grey image has near-zero sharpness."""
    path = _save(Image.new("RGB", (64, 64), (128, 128, 128)), tmp_path / "flat.png")
    row = analyse_image(path)
    assert "blurry" in row["flags"]


def test_tiny_and_stretched_images_flagged(tmp_path: Path) -> None:
    """Size and aspect ratio are separate checks."""
    tiny = _save(Image.new("RGB", (20, 20), (128, 128, 128)), tmp_path / "tiny.png")
    wide = _save(Image.new("RGB", (300, 40), (128, 128, 128)), tmp_path / "wide.png")
    assert "tiny" in analyse_image(tiny, QualityThresholds(min_side=64))["flags"]
    assert "extreme_aspect" in analyse_image(wide)["flags"]
    assert analyse_image(wide)["aspect_ratio"] == pytest.approx(7.5)


def test_clean_image_has_no_flags(tmp_path: Path) -> None:
    """A normal synthetic image passes permissive but sensible thresholds."""
    from labkit.data import make_synthetic_image

    path = tmp_path / "good.png"
    make_synthetic_image(size=96, class_index=0, seed=1).save(path)
    row = analyse_image(
        path,
        QualityThresholds(
            min_side=48,
            min_brightness=5,
            max_brightness=250,
            min_sharpness=5,
        ),
    )
    assert row["ok"], row
    assert row["flags"] == ""
    assert row["width"] == row["height"] == 96


def test_quality_table_and_flags(tmp_path: Path) -> None:
    """The table has the documented columns and counts each flag."""
    from labkit.data import make_synthetic_image

    good = tmp_path / "dataset" / "cat" / "good.png"
    good.parent.mkdir(parents=True)
    make_synthetic_image(size=64, class_index=0, seed=2).save(good)
    dark = _save(Image.new("RGB", (64, 64), (4, 4, 4)), tmp_path / "dataset" / "cat" / "dark.png")
    blurry = _save(
        Image.new("RGB", (64, 64), (100, 100, 100)), tmp_path / "dataset" / "cat" / "flat.png"
    )
    corrupt = tmp_path / "dataset" / "cat" / "bad.png"
    corrupt.write_bytes(b"broken")

    frame = quality_table([good, dark, blurry, corrupt], root=tmp_path / "dataset")
    assert list(frame.columns) == [
        "file",
        "label",
        "width",
        "height",
        "aspect_ratio",
        "brightness",
        "sharpness",
        "flags",
        "ok",
    ]
    flags = flag_counts(frame)
    assert flags["too_dark"] >= 1
    assert flags["blurry"] >= 2  # flat grey and unreadable are both low-detail
    assert flags["unreadable"] == 1
    assert str(frame.loc[frame["file"].str.endswith("good.png"), "ok"].iloc[0]) in {"True", "true"}


def test_save_csv_and_contact_sheet(tmp_path: Path) -> None:
    """quality.csv and a 24-image contact sheet are written."""
    from labkit.data import make_synthetic_image

    root = tmp_path / "dataset"
    for index in range(30):
        path = root / "cat" / f"img_{index:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        make_synthetic_image(size=64, class_index=index % 3, seed=index).save(path)
    frame = quality_table(sorted((root / "cat").glob("*.png")), root=root)
    csv_path = save_quality_csv(frame, tmp_path / "quality.csv")
    assert csv_path.exists()
    assert len(pd.read_csv(csv_path)) == 30

    selected = suspicious_images(frame, limit=24)
    assert len(selected) == 24
    sheet = contact_sheet(frame, tmp_path / "sheet.png", root=root, limit=24)
    assert sheet.exists()
    assert sheet.stat().st_size > 20_000
    hist = quality_histograms(frame, tmp_path / "hist.png")
    assert hist.exists()


def test_missing_file_raises(tmp_path: Path) -> None:
    """One missing path is an error; the table catches it when scanning many."""
    with pytest.raises(FileNotFoundError):
        analyse_image(tmp_path / "nope.png")
    frame = quality_table([tmp_path / "nope.png"], root=tmp_path)
    assert frame.iloc[0]["flags"] == "unreadable"
