"""Run the three Module 2 labs in order (``make run-all``).

This is the full path and may download CIFAR-10 the first time. For a fast CPU
check use ``python -m dlfund.cli smoke`` instead.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
LAB_2_1 = MODULE_ROOT / "labs" / "lab_2_1_ai_ml_dl" / "three_ways.py"
LAB_2_2_NEURON = MODULE_ROOT / "labs" / "lab_2_2_neural_network_components" / "neuron.py"
LAB_2_2_NETWORK = MODULE_ROOT / "labs" / "lab_2_2_neural_network_components" / "network.py"
LAB_2_3 = MODULE_ROOT / "labs" / "lab_2_3_architectures_tour" / "compare_architectures.py"


def run(script: Path, *arguments: str) -> int:
    """Run a Python script in a child process and stream the output."""
    command = [sys.executable, str(script), *arguments]
    print(f"\n$ {' '.join(command)}")
    return subprocess.run(command, cwd=MODULE_ROOT, check=False).returncode


def main() -> int:
    """Run labs 2.1, 2.2 and 2.3."""
    print("== Lab 2.1: three ways to solve one task ==")
    exit_code = run(LAB_2_1, "--epochs", "5")

    print("\n== Lab 2.2: one neuron and one network ==")
    run(LAB_2_2_NEURON)
    run(LAB_2_2_NETWORK)

    print("\n== Lab 2.3: four architectures ==")
    run(LAB_2_3, "--epochs", "3")
    print("\nDone. Figures, tables and run summaries are under outputs/.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
