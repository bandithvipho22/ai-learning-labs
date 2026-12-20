"""Tests for labkit.notebook environment pre-flight verification."""

from __future__ import annotations

import pytest
from labkit.notebook import module_root, setup_notebook, verify_kernel_environment


def test_module_root_finds_module_folder(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    module = tmp_path / "module_01_python"
    notebooks = module / "labs" / "lab_1_3" / "notebooks"
    notebooks.mkdir(parents=True)
    (module / "pyproject.toml").write_text("", encoding="utf-8")
    monkeypatch.chdir(notebooks)
    assert module_root() == module


def test_verify_kernel_environment_passes_in_workspace() -> None:
    assert verify_kernel_environment() == []


def test_setup_notebook_returns_device_quietly() -> None:
    device = setup_notebook(seed=7, device="cpu", quiet=True)
    assert str(device) == "cpu"


def test_setup_notebook_raises_clear_error_on_wrong_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("labkit.notebook.verify_kernel_environment", lambda: ["torchvision"])
    with pytest.raises(RuntimeError, match="Wrong Jupyter kernel selected"):
        setup_notebook(quiet=True)
