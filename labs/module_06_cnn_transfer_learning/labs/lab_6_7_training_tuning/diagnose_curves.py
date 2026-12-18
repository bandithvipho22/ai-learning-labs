"""Slim Lab 6.7 CLI wrapper over ``cnnlab.viz`` and ``cnnlab.tune``."""

from __future__ import annotations

import argparse
from pathlib import Path

from cnnlab import tune
from cnnlab.viz import DEMO_CURVES, plot_demo_curves

MODULE_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    """Print diagnosis for textbook curves and an optional run's ``history.csv``."""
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
    figure = plot_demo_curves(output_dir)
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
