"""Run every Module 6 lab in its fast, offline-friendly mode.

Usage::

    python labs/run_all_labs.py

The script uses short synthetic runs, so it finishes in a couple of minutes on a
CPU. Full CIFAR-10 and pretrained-weight runs are separate commands documented
in each lab README.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]

COMMANDS = [
    [
        sys.executable,
        "labs/lab_6_1_environment_api/environment_api.py",
        "--size",
        "512",
        "--repeats",
        "2",
    ],
    [sys.executable, "labs/lab_6_1_environment_api/api_client.py", "--offline"],
    [sys.executable, "labs/lab_6_2_architecture_learning_process/architecture.py", "--smoke"],
    [sys.executable, "labs/lab_6_3_forward_backprop/forward_backprop.py"],
    [sys.executable, "labs/lab_6_4_losses_activations_optimizers/experiments.py", "--smoke"],
    [sys.executable, "labs/lab_6_5_build_train_cnn/train_smallcnn.py", "--smoke"],
    [sys.executable, "labs/lab_6_6_transfer_learning/compare_models.py", "--smoke"],
    [sys.executable, "labs/lab_6_7_training_tuning/tune_experiment.py", "--smoke", "--trials", "2"],
    [sys.executable, "labs/lab_6_7_training_tuning/seed_variance.py", "--smoke"],
    [sys.executable, "labs/lab_6_7_training_tuning/diagnose_curves.py"],
]


def main() -> int:
    """Run each command in order and stop at the first failure."""
    for index, command in enumerate(COMMANDS, start=1):
        print(f"\n=== Lab step {index}/{len(COMMANDS)}: {' '.join(command[1:])} ===")
        completed = subprocess.run(command, cwd=MODULE_ROOT, check=False)
        if completed.returncode != 0:
            print(f"FAILED with exit code {completed.returncode}")
            return completed.returncode
    print("\nAll fast lab steps finished. Open outputs/ for figures and CSVs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
