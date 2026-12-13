"""Tests for synthetic data and checksums."""

from pathlib import Path

from labkit.data import (
    imagefolder_counts,
    make_synthetic_image,
    make_synthetic_imagefolder,
    sha256_file,
)
from PIL import Image


def test_synthetic_image_is_rgb_and_sized():
    image = make_synthetic_image(size=32, class_index=1, seed=3)
    assert image.size == (32, 32)
    assert image.mode == "RGB"


def test_synthetic_image_is_deterministic():
    a = make_synthetic_image(size=16, class_index=0, seed=9)
    b = make_synthetic_image(size=16, class_index=0, seed=9)
    assert a.tobytes() == b.tobytes()


def test_synthetic_imagefolder_layout_and_counts(tmp_path: Path):
    info = make_synthetic_imagefolder(
        tmp_path / "data", classes=("cat", "dog"), per_class=10, size=24, seed=1
    )
    assert info["classes"] == ["cat", "dog"]
    for split in ("train", "val", "test"):
        for class_name in ("cat", "dog"):
            folder = tmp_path / "data" / split / class_name
            files = list(folder.iterdir())
            assert len(files) == info["counts"][split][class_name]
    total = sum(sum(split.values()) for split in info["counts"].values())
    assert total == 20
    sample = next((tmp_path / "data" / "train" / "cat").iterdir())
    with Image.open(sample) as opened:
        assert opened.size == (24, 24)


def test_counts_match_imagefolder(tmp_path: Path):
    make_synthetic_imagefolder(tmp_path / "data", per_class=6, size=16)
    counts = imagefolder_counts(tmp_path / "data" / "train")
    assert counts == {"cat": 4, "dog": 4}


def test_sha256_file(tmp_path: Path):
    path = tmp_path / "file.txt"
    path.write_text("hello", encoding="utf-8")
    assert sha256_file(path) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_rejects_bad_splits(tmp_path: Path):
    try:
        make_synthetic_imagefolder(tmp_path / "x", splits=(0.5, 0.5, 0.5))
    except ValueError as exc:
        assert "sum" in str(exc)
    else:
        raise AssertionError("invalid splits must be rejected")
