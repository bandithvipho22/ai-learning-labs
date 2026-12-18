"""Slim Lab 6.6 CLI wrapper over ``cnnlab.transfer``."""

from __future__ import annotations

import argparse
from pathlib import Path

from cnnlab.transfer import run_transfer_comparison

MODULE_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    """Compare SmallCNN from scratch, ResNet-18 frozen and ResNet-18 fine-tuned."""
    parser = argparse.ArgumentParser(description="Frozen backbone versus fine-tuning")
    parser.add_argument("--smoke", action="store_true", help="random weights on synthetic data")
    parser.add_argument("--device", default=None, help="cpu, cuda or auto")
    parser.add_argument("--include-mobilenet", action="store_true", help="add MobileNetV3-Small")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_6"),
        help="artefact folder",
    )
    args = parser.parse_args(argv)

    summary = run_transfer_comparison(
        MODULE_ROOT,
        Path(args.output_dir),
        smoke=bool(args.smoke),
        device=args.device,
        include_mobilenet=bool(args.include_mobilenet),
    )
    print("\n== Comparison ==")
    header = f"{'model':<30}{'val acc':>9}{'test acc':>10}{'params':>12}{'seconds':>10}"
    print(header)
    for row in summary["rows"]:
        print(
            f"{row['model']:<30}{row['val_accuracy']:>9.3f}{row['test_accuracy']:>10.3f}"
            f"{row['trainable_parameters']:>12,}{row['seconds']:>10.1f}"
        )
    print(f"\nCSV    : {summary['csv']}")
    print(f"Chart  : {summary['chart']}")
    print(f"Summary: {summary['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
