"""Tests for the summary statistics."""

from __future__ import annotations

import json
from pathlib import Path

from image_folder_inspector.scan import ImageRecord
from image_folder_inspector.stats import (
    _number_stats,
    format_summary,
    save_summary,
    summarise,
)


def _record(
    name: str,
    class_name: str,
    width: int | None,
    height: int | None,
    size: int,
    problem: str = "",
    image_format: str = "PNG",
) -> ImageRecord:
    return ImageRecord(
        file=name,
        class_name=class_name,
        format=image_format,
        width=width,
        height=height,
        mode="RGB" if width else "",
        bytes=size,
        problem=problem,
    )


def test_number_stats_handles_values_and_empty_input() -> None:
    assert _number_stats([2, 4, 9]) == {"min": 2, "median": 4, "mean": 5.0, "max": 9}
    assert _number_stats([]) == {"min": None, "median": None, "mean": None, "max": None}


def test_summarise_counts_classes_formats_and_problems() -> None:
    records = [
        _record("cat/ok.png", "cat", 100, 80, 1000),
        _record("cat/wide.png", "cat", 120, 80, 2000),
        _record("dog/tiny.png", "dog", 8, 8, 50, problem="tiny"),
        _record("dog/zero.png", "dog", None, None, 0, problem="zero bytes"),
    ]
    summary = summarise(records)

    assert summary["total_images"] == 4
    assert summary["ok_images"] == 3
    assert summary["problem_images"] == 2
    assert summary["classes"] == {"cat": 2, "dog": 2}
    assert summary["formats"] == {"png": 4}
    assert summary["problems"] == {"tiny": 1, "zero bytes": 1}
    assert summary["sizes"]["width"]["min"] == 8
    assert summary["sizes"]["width"]["max"] == 120
    assert summary["sizes"]["total_bytes"] == 3050


def test_empty_scan_summarises_to_zeroes() -> None:
    summary = summarise([])
    assert summary["total_images"] == 0
    assert summary["ok_images"] == 0
    assert summary["classes"] == {}
    assert summary["sizes"]["width"]["mean"] is None


def test_format_summary_contains_the_important_numbers() -> None:
    summary = summarise([_record("cat/ok.png", "cat", 100, 80, 1024)])
    text = format_summary(summary)
    assert "Image folder summary" in text
    assert "cat" in text
    assert "1" in text
    assert "width" in text


def test_save_summary_writes_json(tmp_path: Path) -> None:
    summary = summarise([_record("cat/ok.png", "cat", 100, 80, 1024)])
    out = tmp_path / "nested" / "summary.json"
    written = save_summary(summary, out)
    assert written == out
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["total_images"] == 1
    assert loaded["classes"] == {"cat": 1}
