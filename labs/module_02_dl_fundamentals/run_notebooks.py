"""Execute the three Module 2 teaching notebooks.

Run from the module folder:

    uv run python run_notebooks.py

Executed copies are written to ``outputs/notebooks/``; the committed notebooks
stay clean. Notebooks use CUDA automatically when it is available.
"""

from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

MODULE_ROOT = Path(__file__).resolve().parent
NOTEBOOKS = MODULE_ROOT / "labs"
OUT_DIR = MODULE_ROOT / "outputs" / "notebooks"


def main() -> int:
    """Execute every ``lab_*/notebooks/*.ipynb`` file."""
    sources = sorted(NOTEBOOKS.glob("lab_*/notebooks/*.ipynb"))
    if not sources:
        print("No notebooks found.")
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for source in sources:
        notebook = nbformat.read(source, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(source.parent)}},
        )
        try:
            client.execute()
        except CellExecutionError as exc:
            failures += 1
            print(f"FAILED {source.name}: {exc}")
            continue
        destination = OUT_DIR / source.name
        nbformat.write(notebook, destination)
        print(f"executed {source.relative_to(MODULE_ROOT)} -> {destination}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
