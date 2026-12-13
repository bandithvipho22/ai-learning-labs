"""Tests for the Lab 1.2 project scaffolder."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def new_project(load_script):
    path = (
        Path(__file__).resolve().parents[1]
        / "labs"
        / "lab_1_2_project_management"
        / "new_project.py"
    )
    return load_script("new_project", path)


def test_scaffold_creates_the_standard_layout(new_project, tmp_path: Path) -> None:
    dest = tmp_path / "image-classifier"
    actions = new_project.scaffold(dest)

    for folder in ("data/raw", "data/processed", "notebooks", "src", "models", "tests"):
        assert (dest / folder).is_dir(), folder
    for filename in ("README.md", ".gitignore", "requirements.txt", "src/__init__.py"):
        assert (dest / filename).is_file(), filename

    readme = (dest / "README.md").read_text(encoding="utf-8")
    assert "image-classifier" in readme
    assert "pip install -r requirements.txt" in readme
    assert "Results" in readme
    assert "data/raw/" in (dest / ".gitignore").read_text(encoding="utf-8")
    assert not (dest / ".git").exists()
    assert any(action.kind == "folder" for action in actions)
    assert len(actions) == 11


def test_dry_run_writes_nothing(new_project, tmp_path: Path) -> None:
    dest = tmp_path / "dry"
    actions = new_project.scaffold(dest, dry_run=True)
    assert actions
    assert not dest.exists()


def test_existing_folder_requires_force(new_project, tmp_path: Path) -> None:
    dest = tmp_path / "existing"
    dest.mkdir()
    (dest / "notes.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(FileExistsError):
        new_project.scaffold(dest)

    new_project.scaffold(dest, force=True)
    assert (dest / "README.md").is_file()
    assert (dest / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_main_reports_conflict(new_project, tmp_path: Path, capsys) -> None:
    dest = tmp_path / "conflict"
    dest.mkdir()
    (dest / "file.txt").write_text("x", encoding="utf-8")
    assert new_project.main(["--dest", str(dest)]) == 1
    assert "already exists" in capsys.readouterr().out


def test_main_json_output(new_project, tmp_path: Path, capsys) -> None:
    dest = tmp_path / "json-demo"
    assert new_project.main(["--dest", str(dest), "--json"]) == 0
    output = capsys.readouterr().out
    assert '"kind"' in output
    assert dest.is_dir()
