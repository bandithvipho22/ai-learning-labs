"""Execute all committed teaching notebooks across the workspace (or selected modules).

Committed ``.ipynb`` files keep cleared outputs for clean git diffs and pass
``scripts/audit_repo.py``. Executed copies (with inline figures and tables) are
written to each module's ``outputs/notebooks/`` directory.

Usage::

    uv run python scripts/run_notebooks.py
    uv run python scripts/run_notebooks.py --module module_02_dl_fundamentals
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

LABS_ROOT = Path(__file__).resolve().parents[1]


def find_notebooks(module_filter: str | None = None) -> list[tuple[Path, Path]]:
    """Return ``(module_dir, notebook_path)`` pairs for teaching notebooks."""
    pairs: list[tuple[Path, Path]] = []
    for module_dir in sorted(LABS_ROOT.glob("module_*")):
        if not module_dir.is_dir():
            continue
        if module_filter and module_dir.name != module_filter:
            continue
        for nb_path in sorted(module_dir.rglob("*.ipynb")):
            if any(
                part in {"outputs", "data", ".ipynb_checkpoints", "student_template"}
                for part in nb_path.parts
            ):
                continue
            pairs.append((module_dir, nb_path))
    return pairs


def execute_notebooks(
    module_filter: str | None = None,
    timeout: int = 900,
    cwd_mode: str = "notebook",
) -> int:
    """Execute matched notebooks and save populated copies to ``outputs/notebooks/``."""
    pairs = find_notebooks(module_filter)
    if not pairs:
        print("No teaching notebooks matched.")
        return 0

    os.environ.setdefault("IPYTHONDIR", tempfile.mkdtemp(prefix="agy_ipython_"))
    os.environ.setdefault("JUPYTER_DATA_DIR", str(Path(sys.prefix) / "share" / "jupyter"))

    failures = 0
    for module_dir, source in pairs:
        out_dir = module_dir / "outputs" / "notebooks"
        out_dir.mkdir(parents=True, exist_ok=True)
        notebook = nbformat.read(source, as_version=4)
        exec_path = str(LABS_ROOT) if cwd_mode == "workspace" else str(source.parent)
        client = NotebookClient(
            notebook,
            timeout=timeout,
            kernel_name="ai-models-labs",
            resources={"metadata": {"path": exec_path}},
        )
        t0 = time.perf_counter()
        try:
            client.execute()
        except CellExecutionError as exc:
            failures += 1
            print(f"FAILED {source.relative_to(LABS_ROOT)}: {exc}")
            continue
        elapsed = time.perf_counter() - t0
        destination = out_dir / source.name
        nbformat.write(notebook, destination)
        print(
            f"OK ({elapsed:5.1f}s) {source.relative_to(LABS_ROOT)} -> "
            f"{destination.relative_to(LABS_ROOT)}"
        )
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Execute teaching notebooks with nbclient.")
    parser.add_argument("--module", default=None, help="Run only one module folder name.")
    parser.add_argument("--timeout", type=int, default=900, help="Per-cell timeout in seconds.")
    parser.add_argument(
        "--cwd-mode",
        choices=("notebook", "workspace"),
        default="notebook",
        help="Execute from each notebook's folder ('notebook') or from labs/ ('workspace').",
    )
    args = parser.parse_args(argv)
    return execute_notebooks(args.module, timeout=args.timeout, cwd_mode=args.cwd_mode)


if __name__ == "__main__":
    raise SystemExit(main())
