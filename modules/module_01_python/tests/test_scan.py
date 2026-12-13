"""Tests for image scanning and CSV writing."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from image_folder_inspector.scan import (
    CSV_COLUMNS,
    class_name_for,
    find_images,
    scan_folder,
    scan_image,
    write_csv,
)
from labkit import make_synthetic_imagefolder
from labkit.data import make_synthetic_image


def _sample_folder(tmp_path: Path) -> Path:
    """Create a two-class folder with one broken and one tiny image."""
    root = tmp_path / "data"
    make_synthetic_imagefolder(
        root, classes=("cat", "dog"), per_class=6, size=48, splits=(0.6, 0.2, 0.2), seed=3
    )
    (root / "train" / "cat" / "zero.png").write_bytes(b"")
    (root / "train" / "cat" / "truncated.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
    make_synthetic_image(size=8, class_index=1, seed=3).save(root / "train" / "dog" / "tiny.png")
    return root


def test_find_images_finds_all_supported_files(tmp_path: Path) -> None:
    root = _sample_folder(tmp_path)
    images = find_images(root)
    assert len(images) == 6 * 2 + 3
    assert all(path.is_file() for path in images)
    assert images == sorted(images)


def test_find_images_rejects_missing_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_images(tmp_path / "missing")
    file_path = tmp_path / "file.txt"
    file_path.write_text("not a folder", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        find_images(file_path)


def test_scan_folder_reports_metadata_and_problems(tmp_path: Path) -> None:
    root = _sample_folder(tmp_path)
    records = scan_folder(root, min_side=16)
    by_name = {Path(record.file).name: record for record in records}

    assert len(records) == 15
    assert by_name["zero.png"].problem == "zero bytes"
    assert by_name["zero.png"].width is None
    assert by_name["truncated.png"].problem == "unreadable"
    assert by_name["tiny.png"].problem == "tiny"
    assert by_name["tiny.png"].width == 8

    good = next(record for record in records if record.problem == "" and record.class_name == "cat")
    assert good.format.lower() == "png"
    assert good.width == 48
    assert good.height == 48
    assert good.mode == "RGB"
    assert good.bytes > 0
    assert "cat" in good.file


def test_scan_image_does_not_raise_for_broken_file(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "cat").mkdir(parents=True)
    broken = root / "cat" / "bad.jpg"
    broken.write_bytes(b"not an image")
    record = scan_image(broken, root)
    assert record.problem == "unreadable"
    assert record.width is None
    assert record.format == "JPG"


def test_class_name_for_uses_parent_folder(tmp_path: Path) -> None:
    root = tmp_path / "data"
    nested = root / "train" / "dog"
    nested.mkdir(parents=True)
    assert class_name_for(nested / "a.png", root) == "dog"
    assert class_name_for(root / "a.png", root) == "unlabelled"


def test_write_csv_has_expected_header_and_rows(tmp_path: Path) -> None:
    root = _sample_folder(tmp_path)
    records = scan_folder(root)
    out = tmp_path / "out" / "summary.csv"
    written = write_csv(records, out)

    assert written == out
    with out.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 15
    assert rows[0].keys() == set(CSV_COLUMNS)
    assert any(row["problem"] == "zero bytes" for row in rows)


def test_records_use_relative_posix_paths(tmp_path: Path) -> None:
    root = _sample_folder(tmp_path)
    records = scan_folder(root)
    assert all(not Path(record.file).is_absolute() for record in records)
    assert all("\\" not in record.file for record in records)
