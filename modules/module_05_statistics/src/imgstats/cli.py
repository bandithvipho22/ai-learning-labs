"""Command line interface for the image statistics toolkit.

Examples::

    python -m imgstats.cli smoke
    python -m imgstats.cli report --data data/pets_mini --out reports
    python -m imgstats.cli report --smoke
    python -m imgstats.cli data --per-class 60
    python -m imgstats.cli features --data data/pets_mini --out outputs/features.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from labkit import make_synthetic_imagefolder
from labkit.io import load_yaml

from imgstats.features import extract_features, save_features
from imgstats.report import build_report

logger = logging.getLogger("imgstats")

MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "eda.yaml"
DEFAULT_DATA = MODULE_ROOT / "data" / "pets_mini"
DEFAULT_OUT = MODULE_ROOT / "reports"


def _resolve(path: str | Path) -> Path:
    """Resolve a path against the module root when it is relative."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else MODULE_ROOT / candidate


def _load_config(path: str | Path | None) -> dict[str, Any]:
    """Read an optional YAML config, returning an empty mapping when absent."""
    if path is None:
        if not DEFAULT_CONFIG.is_file():
            return {}
        path = DEFAULT_CONFIG
    config_path = _resolve(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    return load_yaml(config_path)


def _run_report(args: argparse.Namespace) -> int:
    """Handle the ``report`` verb."""
    config = _load_config(args.config)
    data = _resolve(args.data or config.get("data", DEFAULT_DATA))
    out = _resolve(args.out or config.get("out", DEFAULT_OUT))
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    limit = args.limit if args.limit is not None else config.get("limit")
    thresholds = config.get("thresholds")

    if args.smoke and not data.is_dir():
        logger.info("Smoke mode: creating synthetic images under %s", out / "smoke_data")
        make_synthetic_imagefolder(
            out / "smoke_data",
            classes=("cat", "dog", "bird"),
            per_class=9,
            size=64,
            splits=(0.6, 0.2, 0.2),
            seed=seed,
        )
        data = out / "smoke_data"

    try:
        result = build_report(
            data,
            out,
            smoke=args.smoke,
            seed=seed,
            limit=int(limit) if limit is not None else None,
            thresholds=thresholds,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    logger.info("Features: %s", result.features_csv)
    logger.info("Report:   %s", result.report_path)
    for figure in result.figures:
        logger.info("Figure:   %s", figure)
    logger.info("Findings: %d", len(result.findings))
    return 0


def _run_smoke(args: argparse.Namespace) -> int:
    """Handle the ``smoke`` verb: synthetic data, tiny report, no network."""
    out = _resolve(args.out)
    data_dir = out / "synthetic_images"
    logger.info("Generating synthetic images in %s", data_dir)
    make_synthetic_imagefolder(
        data_dir,
        classes=("cat", "dog", "bird"),
        per_class=args.per_class,
        size=64,
        splits=(0.6, 0.2, 0.2),
        seed=args.seed,
    )
    try:
        result = build_report(data_dir, out, smoke=True, seed=args.seed)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info("Smoke report: %s", result.report_path)
    logger.info("Figures: %d; findings: %d", len(result.figures), len(result.findings))
    return 0


def _run_features(args: argparse.Namespace) -> int:
    """Handle the ``features`` verb."""
    data = _resolve(args.data)
    out = _resolve(args.out)
    try:
        frame = extract_features(data, limit=args.limit, seed=args.seed)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    path = save_features(frame, out)
    logger.info("Wrote %d rows to %s", len(frame), path)
    return 0


def _run_data(args: argparse.Namespace) -> int:
    """Handle the ``data`` verb: download and filter Oxford-IIIT Pet."""
    from labkit import prepare_pets_mini

    destination = _resolve(args.dest)
    logger.info("Preparing Oxford-IIIT Pet into %s (network required)", destination)
    try:
        summary = prepare_pets_mini(
            dest=destination,
            download_root=destination.parent,
            per_class=args.per_class,
            classes=tuple(args.classes),
            download=True,
            seed=args.seed,
        )
    except Exception as exc:  # noqa: BLE001 - the message is the useful part
        logger.error("Could not prepare the dataset: %s", exc)
        return 2
    logger.info("Prepared %s", summary["root"])
    for split, counts in summary["counts"].items():
        logger.info("%s: %s", split, counts)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser with every verb documented."""
    parser = argparse.ArgumentParser(
        prog="python -m imgstats.cli",
        description=(
            "Descriptive statistics, probability simulations and inference for image datasets. "
            "Verbs: report (EDA report), smoke (synthetic quick run), features (CSV only), "
            "data (download mini pets)."
        ),
        epilog=(
            "Examples: python -m imgstats.cli smoke | "
            "python -m imgstats.cli report --data data/pets_mini --out reports | "
            "python -m imgstats.cli report --smoke"
        ),
    )
    subparsers = parser.add_subparsers(dest="verb", required=True)

    report = subparsers.add_parser("report", help="Build the full EDA report.")
    report.add_argument("--data", type=Path, help="ImageFolder dataset root.")
    report.add_argument("--out", type=Path, help="Report folder (default: reports).")
    report.add_argument("--config", type=Path, help="YAML config (default: configs/eda.yaml).")
    report.add_argument("--smoke", action="store_true", help="Reduced synthetic run.")
    report.add_argument("--limit", type=int, help="Maximum number of images.")
    report.add_argument("--seed", type=int, help="Sampling and simulation seed.")
    report.set_defaults(handler=_run_report)

    smoke = subparsers.add_parser("smoke", help="Synthetic data and a fast report.")
    smoke.add_argument("--out", type=Path, default=Path("outputs/smoke"), help="Output folder.")
    smoke.add_argument("--per-class", type=int, default=9, help="Synthetic images per class.")
    smoke.add_argument("--seed", type=int, default=42, help="Synthetic data seed.")
    smoke.set_defaults(handler=_run_smoke)

    features = subparsers.add_parser("features", help="Write features.csv only.")
    features.add_argument("--data", type=Path, default=DEFAULT_DATA, help="Dataset root.")
    features.add_argument(
        "--out", type=Path, default=Path("outputs/features.csv"), help="Destination CSV."
    )
    features.add_argument("--limit", type=int, help="Maximum number of images.")
    features.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    features.set_defaults(handler=_run_features)

    data = subparsers.add_parser("data", help="Download and prepare mini Oxford-IIIT Pet.")
    data.add_argument("--dest", type=Path, default=Path("data/pets_mini"), help="Destination.")
    data.add_argument("--per-class", type=int, default=200, help="Images kept per class.")
    data.add_argument("--classes", nargs="+", default=["cat", "dog"], help="Classes to keep.")
    data.add_argument("--seed", type=int, default=42, help="Shuffle seed.")
    data.set_defaults(handler=_run_data)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface.

    Args:
        argv: Optional argument list for tests. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 2 when an input is missing.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
