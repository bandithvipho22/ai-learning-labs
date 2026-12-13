"""Tests for the command line interface, using synthetic data only."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from image_folder_inspector.cli import main


def test_sample_and_scan_write_csv_and_summary(tmp_path: Path) -> None:
    root = tmp_path / "sample"
    assert main(["sample", "--root", str(root), "--per-class", "4", "--size", "48"]) == 0
    assert (root / "train").is_dir()

    csv_path = tmp_path / "out" / "summary.csv"
    assert main(["scan", "--path", str(root), "--out", str(csv_path)]) == 0
    assert csv_path.exists()
    summary_path = csv_path.with_suffix(".json")
    assert summary_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert set(rows[0]) == {
        "file",
        "class",
        "format",
        "width",
        "height",
        "mode",
        "bytes",
        "problem",
    }

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_images"] == len(rows)
    assert summary["problem_images"] >= 2


def test_scan_missing_folder_returns_2(tmp_path: Path) -> None:
    exit_code = main(
        ["scan", "--path", str(tmp_path / "missing"), "--out", str(tmp_path / "x.csv")]
    )
    assert exit_code == 2
    assert not (tmp_path / "x.csv").exists()


def test_scan_reads_config_defaults(tmp_path: Path) -> None:
    root = tmp_path / "sample"
    main(["sample", "--root", str(root), "--per-class", "3", "--no-problems"])
    out = tmp_path / "from_config.csv"
    config = tmp_path / "config.yaml"
    config.write_text(
        f"data:\n  path: {root.as_posix()}\n"
        "  extensions: ['.png']\n"
        "image:\n  min_side: 16\n"
        f"output:\n  csv: {out.as_posix()}\n",
        encoding="utf-8",
    )
    assert main(["scan", "--config", str(config)]) == 0
    assert out.exists()
    assert out.with_suffix(".json").exists()


def test_smoke_verb_is_self_contained(tmp_path: Path) -> None:
    root = tmp_path / "smoke_data"
    out = tmp_path / "smoke.csv"
    assert main(["smoke", "--root", str(root), "--out", str(out)]) == 0
    assert out.exists()
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["total_images"] >= 10
    assert summary["problems"]


def test_json_out_override(tmp_path: Path) -> None:
    root = tmp_path / "sample"
    main(["sample", "--root", str(root), "--per-class", "3", "--no-problems"])
    csv_path = tmp_path / "a.csv"
    json_path = tmp_path / "reports" / "custom.json"
    assert (
        main(
            [
                "scan",
                "--path",
                str(root),
                "--out",
                str(csv_path),
                "--json-out",
                str(json_path),
            ]
        )
        == 0
    )
    assert json_path.exists()
    assert not csv_path.with_suffix(".json").exists()
