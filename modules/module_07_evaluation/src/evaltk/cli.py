"""Command line interface for the evaluation toolkit.

Examples::

    python -m evaltk.cli report --pred outputs/resnet18/predictions.npz --classes cat dog
    python -m evaltk.cli report --config configs/evaluation.yaml
    python -m evaltk.cli smoke
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from labkit.io import load_yaml

from evaltk.predictions import (
    degrade_predictions,
    load_predictions,
    make_synthetic_predictions,
    save_predictions,
)
from evaltk.report import TestSetAlreadyUsedError, build_report

logger = logging.getLogger("evaltk")

MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "evaluation.yaml"


def _resolve(path: str | Path) -> Path:
    """Resolve a relative path against the module root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else MODULE_ROOT / candidate


def _load_config(path: str | Path | None) -> dict[str, Any]:
    """Load an optional YAML config."""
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
    try:
        config = _load_config(args.config)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 2

    pred_value = args.pred or config.get("predictions")
    if not pred_value:
        logger.error("No prediction file. Pass --pred or set predictions in the config.")
        return 2
    pred_path = _resolve(pred_value)
    out = _resolve(args.out or config.get("out", "reports"))
    comparison = args.compare or config.get("comparison", {}).get("predictions")
    comparison_path = _resolve(comparison) if comparison else None
    comparison_name = (
        args.compare_name
        or config.get("comparison", {}).get("name")
        or (Path(comparison).stem if comparison else "comparison model")
    )
    n_boot = int(args.n_boot if args.n_boot is not None else config.get("n_boot", 2000))
    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    bins = int(
        args.calibration_bins
        if args.calibration_bins is not None
        else config.get("calibration_bins", 10)
    )
    model_name = args.model_name or config.get("model_name")
    classes = args.classes or config.get("classes")
    if args.classes is None and classes and pred_path.is_file():
        available = load_predictions(pred_path).classes
        if set(available) != set(classes) or len(available) != len(classes):
            logger.warning(
                "Config classes %s do not match the prediction file %s; using the file order.",
                classes,
                available,
            )
            classes = None
    gallery = int(
        args.gallery_size if args.gallery_size is not None else config.get("gallery_size", 12)
    )

    try:
        result = build_report(
            pred_path,
            out,
            model_name=model_name,
            classes=list(classes) if classes else None,
            force=args.force,
            compare_path=comparison_path,
            compare_name=str(comparison_name),
            n_boot=n_boot,
            seed=seed,
            calibration_bins=bins,
            gallery_size=gallery,
            goal=args.goal or config.get("goal"),
        )
    except TestSetAlreadyUsedError as exc:
        logger.error("%s", exc)
        return 3
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2

    logger.info("Markdown report: %s", result.report_md)
    logger.info("HTML report:     %s", result.report_html)
    logger.info("Figures:         %d", len(result.figures))
    logger.info(
        "Accuracy %.3f, macro F1 %.3f",
        result.metrics["accuracy"],
        result.metrics["macro"]["f1"],
    )
    return 0


def _run_smoke(args: argparse.Namespace) -> int:
    """Handle the ``smoke`` verb: synthetic predictions and a full report."""
    out = _resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    predictions = make_synthetic_predictions(
        n_per_class=args.per_class, classes=("cat", "dog", "bird"), seed=args.seed
    )
    pred_path = save_predictions(
        out / "predictions.npz",
        y_true=predictions.y_true,
        y_pred=predictions.y_pred,
        probs=predictions.probs,
        classes=predictions.classes,
        files=predictions.files,
        meta=predictions.meta,
    )
    baseline = degrade_predictions(predictions, flip_fraction=0.14, seed=args.seed + 1)
    baseline_path = save_predictions(
        out / "baseline_predictions.npz",
        y_true=baseline.y_true,
        y_pred=baseline.y_pred,
        probs=baseline.probs,
        classes=baseline.classes,
        files=baseline.files,
        meta=baseline.meta,
    )
    logger.info("Synthetic predictions: %s", pred_path)
    logger.info("Synthetic baseline:    %s", baseline_path)
    try:
        result = build_report(
            pred_path,
            out / "reports",
            model_name="SmallCNN (synthetic smoke)",
            force=True,
            compare_path=baseline_path,
            compare_name="Baseline CNN (synthetic)",
            n_boot=args.n_boot,
            seed=args.seed,
            goal=(
                "Smoke run: check that the evaluation pipeline produces metrics, figures "
                "and a complete report from prediction files."
            ),
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 2
    logger.info("Smoke report: %s", result.report_md)
    logger.info("Smoke HTML:   %s", result.report_html)
    logger.info("Figures:      %d", len(result.figures))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the parser with documented verbs."""
    parser = argparse.ArgumentParser(
        prog="python -m evaltk.cli",
        description=(
            "Evaluate image-classifier predictions. Verbs: report (metrics, confusion "
            "matrices, error analysis, comparison, markdown and HTML) and smoke (synthetic "
            "end-to-end run)."
        ),
        epilog=(
            "Example: python -m evaltk.cli report --pred outputs/resnet18/predictions.npz "
            "--classes cat dog --out reports"
        ),
    )
    subparsers = parser.add_subparsers(dest="verb", required=True)

    report = subparsers.add_parser("report", help="Build the evaluation report.")
    report.add_argument("--pred", type=Path, help="Prediction archive (.npz).")
    report.add_argument("--classes", nargs="+", help="Class names in probability order.")
    report.add_argument("--out", type=Path, help="Report folder (default: reports).")
    report.add_argument("--model-name", help="Name shown in the report.")
    report.add_argument(
        "--config", type=Path, help="YAML config (default: configs/evaluation.yaml)."
    )
    report.add_argument(
        "--compare", type=Path, help="Second prediction archive on the same test set."
    )
    report.add_argument("--compare-name", help="Name of the second model.")
    report.add_argument(
        "--force",
        action="store_true",
        help="Allow a repeated test-set evaluation; records that it was forced.",
    )
    report.add_argument("--n-boot", type=int, help="Bootstrap resamples (default: 2000).")
    report.add_argument("--seed", type=int, help="Bootstrap seed (default: 42).")
    report.add_argument("--calibration-bins", type=int, help="Confidence buckets.")
    report.add_argument("--gallery-size", type=int, help="Mistakes shown in the gallery.")
    report.add_argument("--goal", help="One sentence describing the business goal.")
    report.set_defaults(handler=_run_report)

    smoke = subparsers.add_parser("smoke", help="Synthetic predictions and a fast full report.")
    smoke.add_argument("--out", type=Path, default=Path("outputs/smoke"), help="Output folder.")
    smoke.add_argument("--per-class", type=int, default=60, help="Synthetic rows per class.")
    smoke.add_argument("--seed", type=int, default=42, help="Seed.")
    smoke.add_argument("--n-boot", type=int, default=500, help="Bootstrap resamples.")
    smoke.set_defaults(handler=_run_smoke)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface.

    Args:
        argv: Optional argument list for tests.

    Returns:
        Process exit code: 0 success, 2 bad input, 3 test-set guard refusal.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    sys.exit(main())
