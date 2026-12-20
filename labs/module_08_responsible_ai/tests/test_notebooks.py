"""Validate Module 8 notebook layout and end-to-end execution."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import nbformat
import pytest
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_NOTEBOOKS = [
    "lab_8_1_overfitting_regularisation_leakage.ipynb",
    "lab_8_2_imbalance_and_slice_fairness.ipynb",
    "lab_8_3_ethics_model_card_and_hitl.ipynb",
]


def _select_kernel() -> str:
    specs = KernelSpecManager().find_kernel_specs()
    return "ai-models-labs" if "ai-models-labs" in specs else "python3"


def test_expected_notebooks_exist() -> None:
    labs_dir = MODULE_ROOT / "labs"
    entries = [path for path in labs_dir.iterdir() if path.name != ".ipynb_checkpoints"]
    assert all(path.is_file() for path in entries)
    actual = sorted(path.name for path in entries if path.suffix == ".ipynb")
    assert actual == EXPECTED_NOTEBOOKS
    assert not list(labs_dir.rglob("*.py"))


@pytest.mark.parametrize("notebook_name", EXPECTED_NOTEBOOKS)
def test_notebook_executes_cleanly(notebook_name: str) -> None:
    notebook_path = MODULE_ROOT / "labs" / notebook_name
    notebook = nbformat.read(notebook_path, as_version=4)

    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.outputs == []
            assert cell.execution_count is None

    os.environ.setdefault("IPYTHONDIR", tempfile.mkdtemp(prefix="module08_ipython_"))
    os.environ.setdefault("JUPYTER_DATA_DIR", str(Path(sys.prefix) / "share" / "jupyter"))

    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name=_select_kernel(),
        resources={"metadata": {"path": str(notebook_path.parent)}},
    )
    client.execute()

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.outputs for cell in code_cells)
