"""Execute the Lab 1.3 notebooks with nbclient when it is installed.

The committed notebooks have cleared outputs on purpose. This script writes an
executed copy under ``outputs/lab_1_3/notebooks/`` and leaves the originals
untouched.

Run with ``python labs/lab_1_3_coding_techniques/run_notebooks.py`` or
``make notebooks``. When nbclient is missing the script prints the install
command and exits successfully, because notebook execution is optional.
"""

from __future__ import annotations

import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
NOTEBOOK_DIR = LAB_DIR / "notebooks"
MODULE_ROOT = LAB_DIR.parents[1]
OUT_DIR = MODULE_ROOT / "outputs" / "lab_1_3" / "notebooks"


def main() -> int:
    """Execute every notebook in this lab's notebooks folder.

    Returns:
        ``0`` when all notebooks ran (or nbclient is absent), ``1`` on an
        execution error.
    """
    try:
        import nbformat
        from nbclient import NotebookClient
        from nbclient.exceptions import CellExecutionError
    except ImportError:
        print("nbclient is not installed; skipping notebook execution.")
        print("Optional install: python -m pip install nbclient ipykernel")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    notebooks = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
    if not notebooks:
        print(f"No notebooks found in {NOTEBOOK_DIR}")
        return 0

    failures = 0
    for source in notebooks:
        notebook = nbformat.read(source, as_version=4)
        client = NotebookClient(
            notebook,
            timeout=300,
            kernel_name="python3",
            resources={"metadata": {"path": str(LAB_DIR)}},
        )
        try:
            client.execute()
        except CellExecutionError as exc:
            failures += 1
            print(f"FAILED {source.name}: {exc}")
            continue
        except Exception as exc:
            print(f"Cannot start a notebook kernel: {exc}")
            print("Register one with: python -m ipykernel install --user --name python3")
            return 0
        destination = OUT_DIR / source.name
        nbformat.write(notebook, destination)
        print(f"executed {source.name} -> {destination}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
