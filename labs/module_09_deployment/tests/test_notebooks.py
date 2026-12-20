"""Validate Module 9 notebook layout and end-to-end execution."""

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
    "lab_9_1_save_load.ipynb",
    "lab_9_2_fastapi_basics.ipynb",
    "lab_9_3_image_prediction_api.ipynb",
    "lab_9_4_testing_validation.ipynb",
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

    os.environ.setdefault("IPYTHONDIR", tempfile.mkdtemp(prefix="module09_ipython_"))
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
