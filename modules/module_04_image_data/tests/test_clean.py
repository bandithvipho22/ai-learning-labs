"""Cleaning tests: corrupt files, exact duplicates, near-duplicates, tiny images."""

from __future__ import annotations

from pathlib import Path

import pytest
from imgprep.build import build_synthetic
from imgprep.clean import (
    clean_dataset,
    dhash,
    dhash_distance,
    find_near_duplicates,
    inject_demo_problems,
    verify_image,
)
from imgprep.io import iter_images, sha256
from PIL import Image, ImageEnhance


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    """A small synthetic pool with 12 images per class."""
    root = tmp_path / "dataset"
    build_synthetic(root, classes=("cat", "dog"), per_class=12, size=64, seed=3)
    return root


def test_verify_image_accepts_good_and_rejects_corrupt(dataset: Path) -> None:
    """PIL verify catches text pretending to be a PNG."""
    good = next(iter_images(dataset / "raw"))
    ok, error = verify_image(good)
    assert ok
    assert error is None

    corrupt = dataset / "raw" / "cat" / "zz_bad.png"
    corrupt.write_bytes(b"not an image")
    ok, error = verify_image(corrupt)
    assert not ok
    assert error


def test_dhash_ignores_brightness_but_not_content(tmp_path: Path) -> None:
    """A brightness change keeps the hash; a different scene does not."""
    from labkit.data import make_synthetic_image

    first = tmp_path / "first.png"
    brighter = tmp_path / "brighter.png"
    other = tmp_path / "other.png"
    image = make_synthetic_image(size=64, class_index=0, seed=1)
    image.save(first)
    ImageEnhance.Brightness(image).enhance(1.08).save(brighter)
    make_synthetic_image(size=64, class_index=1, seed=1).save(other)

    assert dhash_distance(dhash(first), dhash(brighter)) <= 6
    assert dhash_distance(dhash(first), dhash(other)) > 6


def test_find_near_duplicates_returns_original(tmp_path: Path) -> None:
    """The later file is mapped to the first file and a distance."""
    from labkit.data import make_synthetic_image

    original = tmp_path / "a.png"
    variant = tmp_path / "b.png"
    unrelated = tmp_path / "c.png"
    image = make_synthetic_image(size=64, class_index=2, seed=5)
    image.save(original)
    ImageEnhance.Brightness(image).enhance(1.05).save(variant)
    make_synthetic_image(size=64, class_index=3, seed=6).save(unrelated)

    matches = find_near_duplicates([original, variant, unrelated], threshold=6)
    assert variant in matches
    assert matches[variant][0] == original
    assert unrelated not in matches


def test_clean_dataset_removes_each_fault_and_keeps_raw(dataset: Path) -> None:
    """Every planted fault is logged and the raw files are untouched."""
    inject_demo_problems(dataset / "raw")
    raw_before = list(iter_images(dataset / "raw"))
    hashes_before = {path: sha256(path) for path in raw_before}

    report = clean_dataset(dataset / "raw", dataset, labels=None, min_side=48)

    assert report.total == 30
    assert report.kept == 26
    assert report.removed == 4
    assert report.reasons == {
        "corrupt": 1,
        "exact_duplicate": 1,
        "near_duplicate": 1,
        "too_small": 1,
    }
    assert report.log_path.exists()
    assert report.labels_path.exists()
    assert len(report.kept_frame) == 26

    raw_after = list(iter_images(dataset / "raw"))
    assert len(raw_after) == len(raw_before)
    assert {path: sha256(path) for path in raw_after} == hashes_before
    kept_names = {path.name for path in iter_images(dataset / "clean")}
    assert "zz_demo_duplicate.png" not in kept_names
    assert "zz_demo_near_duplicate.png" not in kept_names
    assert "zz_demo_corrupt.png" not in kept_names
    assert "zz_demo_tiny.png" not in kept_names
    assert "zz_demo_dark.png" in kept_names
    assert "zz_demo_blurry.png" in kept_names


def test_cleaning_log_has_audit_columns(dataset: Path) -> None:
    """Every inspected file has a row, including the kept ones."""
    import pandas as pd

    inject_demo_problems(dataset / "raw")
    report = clean_dataset(dataset / "raw", dataset, labels=None, min_side=48)
    log = pd.read_csv(report.log_path)
    assert list(log.columns) == ["file", "label", "action", "reason", "detail"]
    assert set(log["action"]) == {"kept", "removed"}
    removed = log[log["action"] == "removed"]
    assert set(removed["reason"]) == {
        "corrupt",
        "exact_duplicate",
        "near_duplicate",
        "too_small",
    }


def test_tiny_image_threshold(tmp_path: Path) -> None:
    """A 16x16 image is removed when the minimum side is 48."""
    root = tmp_path / "tiny"
    (root / "raw" / "cat").mkdir(parents=True)
    Image.new("RGB", (16, 16), (120, 120, 120)).save(root / "raw" / "cat" / "small.png")
    report = clean_dataset(root / "raw", root, min_side=48)
    assert report.reasons == {"too_small": 1}


def test_empty_folder_is_honest(tmp_path: Path) -> None:
    """No images is a valid, if useless, result."""
    (tmp_path / "raw" / "cat").mkdir(parents=True)
    report = clean_dataset(tmp_path / "raw", tmp_path)
    assert report.total == 0
    assert report.kept == 0
    assert report.log_path.exists()


def test_clean_requires_raw_folder(tmp_path: Path) -> None:
    """A missing raw folder raises instead of silently doing nothing."""
    with pytest.raises(FileNotFoundError):
        clean_dataset(tmp_path / "nope", tmp_path)
