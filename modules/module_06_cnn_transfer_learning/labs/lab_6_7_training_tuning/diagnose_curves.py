"""Lab 6.7: read learning curves and print a diagnosis with advice.

The script demonstrates the three canonical shapes and, when a run exists,
diagnoses its real ``history.csv``::

    python labs/lab_6_7_training_tuning/diagnose_curves.py
    python labs/lab_6_7_training_tuning/diagnose_curves.py --run outputs/smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from labkit.plotting import PALETTE, save_figure, set_style

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from cnnlab import tune  # noqa: E402

DEMO_CURVES = {
    "underfitting": {
        "train": [2.30, 2.29, 2.28, 2.27],
        "val": [2.31, 2.30, 2.29, 2.28],
    },
    "overfitting": {
        "train": [0.90, 0.45, 0.20, 0.05],
        "val": [0.95, 0.55, 0.70, 0.95],
    },
    "healthy": {
        "train": [0.95, 0.55, 0.34, 0.25],
        "val": [0.98, 0.59, 0.38, 0.31],
    },
}


def plot_demo(output_dir: Path) -> Path:
    """Plot the three textbook curve shapes."""
    set_style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for axis, (label, curve), colour in zip(axes, DEMO_CURVES.items(), PALETTE, strict=False):
        epochs = range(1, len(curve["train"]) + 1)
        axis.plot(epochs, curve["train"], marker="o", color=colour, label="train")
        axis.plot(
            epochs, curve["val"], marker="s", linestyle="--", color=colour, label="validation"
        )
        axis.set_title(label)
        axis.set_xlabel("epoch")
        axis.set_ylabel("loss")
        axis.legend()
    fig.suptitle("Learning-curve diagnosis: underfit, overfit, healthy")
    return save_figure(fig, output_dir / "diagnosis_demo.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose learning curves")
    parser.add_argument(
        "--run",
        default=str(MODULE_ROOT / "outputs" / "smoke"),
        help="run folder containing history.csv",
    )
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_7"),
        help="figure folder",
    )
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("== Textbook curves ==")
    for label, curve in DEMO_CURVES.items():
        diagnosis = tune.diagnose_learning_curve(curve["train"], curve["val"])
        print(f"\n{label.upper()}")
        print(f"  evidence : {diagnosis.evidence}")
        print(f"  diagnosis: {diagnosis.label}")
        print(f"  advice   : {diagnosis.advice}")
    figure = plot_demo(output_dir)
    print(f"\nDemo figure: {figure}")

    run_path = Path(args.run)
    history_file = run_path / "history.csv" if run_path.is_dir() else run_path
    if history_file.exists():
        history = tune.load_history(history_file)
        try:
            diagnosis = tune.diagnose_history(history)
        except ValueError as exc:
            print(f"\n== Your run: {history_file} ==")
            print(f"  Cannot diagnose yet: {exc}. Train for at least two epochs.")
        else:
            print(f"\n== Your run: {history_file} ==")
            print(f"  evidence : {diagnosis.evidence}")
            print(f"  diagnosis: {diagnosis.label}")
            print(f"  advice   : {diagnosis.advice}")
    else:
        print(
            f"\nNo history at {history_file}. Run `python -m cnnlab.cli smoke` "
            "or a lab first to diagnose a real run."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
