"""Lesson 5.1 lab: one-page exploratory data analysis.

Run from the module folder::

    python labs/lab_5_1_descriptive_eda/eda.py --smoke

The script writes features.csv, summary tables, five figures and
eda_report.md into ``outputs/lab_5_1`` (or the folder passed with ``--out``).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from labkit import make_synthetic_imagefolder

from imgstats.describe import prioritised_findings
from imgstats.report import build_report

MODULE_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("lab_5_1")


def build_parser() -> argparse.ArgumentParser:
    """Create the lab argument parser."""
    parser = argparse.ArgumentParser(description="EDA report for an ImageFolder dataset.")
    parser.add_argument(
        "--data",
        type=Path,
        default=MODULE_ROOT / "data" / "pets_mini",
        help="Dataset root (default: data/pets_mini).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MODULE_ROOT / "outputs" / "lab_5_1",
        help="Output folder.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use synthetic images so the lab runs without a download.",
    )
    parser.add_argument("--limit", type=int, help="Maximum images to measure.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the lab and print the paths a learner should open."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    data = args.data
    out = args.out

    if args.smoke:
        data = out / "synthetic_images"
        logger.info("Creating synthetic images in %s", data)
        make_synthetic_imagefolder(
            data,
            classes=("cat", "dog"),
            per_class=12,
            size=64,
            splits=(0.6, 0.2, 0.2),
            seed=args.seed,
        )
    if not data.is_dir():
        logger.error(
            "Dataset not found at %s. Run `python -m imgstats.cli data` once, "
            "or add --smoke to use synthetic images.",
            data,
        )
        return 2

    result = build_report(
        data,
        out,
        smoke=args.smoke,
        seed=args.seed,
        limit=args.limit,
    )

    print("\nFeature table (first five rows):")
    print("\n".join(result.features_csv.read_text(encoding="utf-8").splitlines()[:6]))
    print(f"\nReport:  {result.report_path}")
    print("Figures:")
    for figure in result.figures:
        print(f"  {figure}")
    print("\nTop three observations:")
    for finding in prioritised_findings(result.findings, count=3):
        print(f"- {finding['observation']}: {finding['action']}")
    print(
        "\nOpen eda_report.md, then open the five figures. Pick the three findings "
        "that matter most for modelling and write one action for each."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
