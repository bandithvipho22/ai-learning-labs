"""Validate Module 1 single-notebook layout and end-to-end execution."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

MODULE_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = MODULE_ROOT / "labs" / "module_01_python.ipynb"


def _select_kernel() -> str:
    specs = KernelSpecManager().find_kernel_specs()
    return "ai-models-labs" if "ai-models-labs" in specs else "python3"


def test_only_single_module_notebook_exists() -> None:
    actual = sorted(
        path.relative_to(MODULE_ROOT / "labs").as_posix()
        for path in (MODULE_ROOT / "labs").rglob("*.ipynb")
        if ".ipynb_checkpoints" not in path.parts
    )
    assert actual == ["module_01_python.ipynb"]


def test_module_notebook_executes_cleanly() -> None:
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)

    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.outputs == []
            assert cell.execution_count is None

    os.environ.setdefault("IPYTHONDIR", tempfile.mkdtemp(prefix="module01_ipython_"))
    os.environ.setdefault("JUPYTER_DATA_DIR", str(Path(sys.prefix) / "share" / "jupyter"))

    client = NotebookClient(
        notebook,
        timeout=120,
        kernel_name=_select_kernel(),
        resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
    )
    client.execute()

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.outputs for cell in code_cells)
