"""Run the three Module 1 labs in order (``make run-all``).

Lab 1.3 is notebook-first: this runner executes the committed notebooks and
writes executed copies to ``outputs/lab_1_3/notebooks``. The project section
generates a real sample folder and scans it; it does not use a smoke shortcut.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from image_folder_inspector.cli import main as cli_main  # noqa: E402

LAB_1_1 = MODULE_ROOT / "labs" / "lab_1_1_environment_setup" / "check_env.py"
LAB_1_2 = MODULE_ROOT / "labs" / "lab_1_2_project_management" / "new_project.py"
LAB_1_3 = MODULE_ROOT / "labs" / "lab_1_3_coding_techniques"


def run(script: Path, *arguments: str) -> int:
    """Run a Python script in a child process and stream its output."""
    command = [sys.executable, str(script), *arguments]
    print(f"\n$ {' '.join(command)}")
    return subprocess.run(command, cwd=MODULE_ROOT, check=False).returncode


def main() -> int:
    """Run labs 1.1, 1.2 and 1.3 plus a real inspector sample/scan."""
    print("== Lab 1.1: environment check ==")
    exit_code = run(LAB_1_1)
    if exit_code == 1:
        print("Environment check reported a failure; continue to see the other labs.")

    print("\n== Lab 1.2: scaffold a demo project ==")
    exit_code = run(LAB_1_2, "--dest", "outputs/demo_project", "--force")

    print("\n== Lab 1.3: Python, OOP and NumPy/pandas notebooks ==")
    run(LAB_1_3 / "run_notebooks.py")

    print("\n== Image folder inspector: sample and scan ==")
    cli_main(
        ["sample", "--root", "data/sample", "--classes", "cat", "dog", "bird", "--per-class", "8"]
    )
    cli_main(["scan", "--path", "data/sample", "--out", "outputs/summary.csv"])
    print("\nDone. Figures and CSV files are under outputs/.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
