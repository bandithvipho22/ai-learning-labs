"""Manifest hashing and verification tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from blueprint.manifest import (
    build_manifest,
    collect_artifacts,
    file_record,
    verify_manifest,
    write_manifest,
)
from labkit import sha256_file


def test_file_record_matches_sha256(tmp_path: Path) -> None:
    """The manifest hash is the same hash labkit computes."""
    target = tmp_path / "note.txt"
    target.write_bytes(b"reproducible\n")
    record = file_record(tmp_path, target)
    assert record["sha256"] == sha256_file(target)
    assert record["bytes"] == len(b"reproducible\n")
    assert record["path"] == "note.txt"
    assert record["modified_utc"].endswith("Z")


def test_manifest_records_relative_paths_and_config(tmp_path: Path) -> None:
    """Every artefact is listed once, with config and stage records."""
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b.txt").write_text("hello", encoding="utf-8")
    manifest = build_manifest(
        tmp_path,
        config={"seed": 42},
        stages=[{"name": "define", "status": "done"}],
        metrics={"val_accuracy": 0.9},
    )
    paths = [record["path"] for record in manifest["artifacts"]]
    assert paths == ["b.txt", "nested/a.json"]
    assert manifest["config"]["seed"] == 42
    assert manifest["metrics"]["val_accuracy"] == 0.9
    assert manifest["created_utc"].endswith("Z")


def test_manifest_hash_changes_when_file_changes(tmp_path: Path) -> None:
    """A one-byte edit must change the hash, not the path."""
    target = tmp_path / "model.txt"
    target.write_text("weights-1", encoding="utf-8")
    before = file_record(tmp_path, target)
    target.write_text("weights-2", encoding="utf-8")
    after = file_record(tmp_path, target)
    assert before["sha256"] != after["sha256"]
    assert before["path"] == after["path"]


def test_write_and_verify_round_trip(tmp_path: Path) -> None:
    """A clean run verifies; edits and deletions are reported."""
    (tmp_path / "metrics.json").write_text('{"acc": 0.9}', encoding="utf-8")
    (tmp_path / "lifecycle.md").write_text("# Lifecycle\n", encoding="utf-8")
    manifest = build_manifest(
        tmp_path,
        config={"seed": 1},
        stages=[],
        metrics={},
    )
    path = write_manifest(tmp_path, manifest)
    assert path.name == "artifacts.json"

    assert verify_manifest(tmp_path)["ok"] is True

    (tmp_path / "lifecycle.md").write_text("# Changed\n", encoding="utf-8")
    result = verify_manifest(tmp_path)
    assert not result["ok"]
    assert result["changed"] == ["lifecycle.md"]

    (tmp_path / "metrics.json").unlink()
    result = verify_manifest(tmp_path)
    assert "metrics.json" in result["missing"]


def test_manifest_excludes_itself(tmp_path: Path) -> None:
    """Hashing the manifest inside itself would be circular."""
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    write_manifest(tmp_path, build_manifest(tmp_path, config={}, stages=[]))
    records = collect_artifacts(tmp_path)
    assert all(record["path"] != "artifacts.json" for record in records)
    assert [record["path"] for record in records] == ["a.txt"]


def test_canvas_hash_is_recorded(tmp_path: Path) -> None:
    """The planning artefact is part of reproducibility."""
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    canvas = tmp_path / "canvas.yaml"
    canvas.write_text("project: test\n", encoding="utf-8")
    manifest = build_manifest(tmp_path, config={}, stages=[], canvas_path=canvas)
    assert manifest["canvas"]["sha256"] == sha256_file(canvas)


def test_verify_manifest_requires_artifacts_file(tmp_path: Path) -> None:
    """Verifying a folder without a manifest is an error, not a silent pass."""
    with pytest.raises(FileNotFoundError):
        verify_manifest(tmp_path)
