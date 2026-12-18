"""Run the three Module 2 labs in order (``make run-all``).

Supports ``--smoke`` for fast offline synthetic verification and ``--device``
(``cuda``, ``cpu``, ``mps``) to target a specific compute device.
"""

from __future__ import annotations

import argparse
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


def main(argv: list[str] | None = None) -> int:
    """Run labs 2.1, 2.2 and 2.3 and return non-zero if any lab fails."""
    parser = argparse.ArgumentParser(description="Run all Module 2 labs in order.")
    parser.add_argument("--smoke", action="store_true", help="Fast synthetic CPU/GPU check.")
    parser.add_argument("--device", default=None, help="Force cpu, cuda or mps.")
    args = parser.parse_args(argv)

    device_flags = ["--device", args.device] if args.device else []
    smoke_flags = ["--smoke"] if args.smoke else []

    codes: list[int] = []
    print("== Lab 2.1: three ways to solve one task ==")
    codes.append(run(LAB_2_1, *(smoke_flags or ["--epochs", "5"]), *device_flags))

    print("\n== Lab 2.2: one neuron and one network ==")
    codes.append(run(LAB_2_2_NEURON))
    codes.append(run(LAB_2_2_NETWORK, *device_flags))

    print("\n== Lab 2.3: four architectures ==")
    codes.append(run(LAB_2_3, *(smoke_flags or ["--epochs", "3"]), *device_flags))

    print("\nDone. Figures, tables and run summaries are under outputs/.")
    return 1 if any(code != 0 for code in codes) else 0


if __name__ == "__main__":
    raise SystemExit(main())
