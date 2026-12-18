"""Lab 2.1 CLI - one five-class task solved three ways.

1. A hand-written rule on colour histograms.
2. Classical machine learning on HOG-like gradient features.
3. A small PyTorch MLP on raw pixels.

The reusable implementation lives in :mod:`dlfund.baselines` and
:mod:`dlfund.three_ways` so both this CLI and ``notebooks/three_ways.ipynb``
execute the exact same code.
"""

from __future__ import annotations

import argparse

from dlfund.baselines import (
    classical_accuracies,
    colour_histograms,
    hog_like,
    nearest_centroid_accuracy,
)
from dlfund.three_ways import (
    ThreeWaysConfig,
    load_three_ways_config,
    run_three_ways,
    write_findings,
)
from labkit import PRECISIONS

__all__ = [
    "classical_accuracies",
    "colour_histograms",
    "hog_like",
    "main",
    "nearest_centroid_accuracy",
    "write_findings",
]


def build_parser() -> argparse.ArgumentParser:
    """Build the Lab 2.1 argument parser."""
    parser = argparse.ArgumentParser(description="Compare a rule, classical ML and a small MLP.")
    parser.add_argument(
        "--config", default=None, help="Optional YAML config (default: configs/three_ways.yaml)."
    )
    parser.add_argument("--smoke", action="store_true", help="Synthetic data, one epoch.")
    parser.add_argument("--data-root", default=None, help="Dataset cache directory.")
    parser.add_argument("--out", default=None, help="Explicit output directory.")
    parser.add_argument("--epochs", type=int, default=None, help="MLP epochs (default 5, smoke 1).")
    parser.add_argument("--per-class", type=int, default=None, help="Images per class.")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=1e-2, help="MLP Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no-download", action="store_true", help="Never download CIFAR-10.")
    parser.add_argument("--device", default=None, help="Force cpu, cuda or mps (default: auto).")
    parser.add_argument(
        "--precision",
        choices=list(PRECISIONS),
        default="auto",
        help="CUDA floating-point precision (default: auto).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the three-way comparison from the command line."""
    args = build_parser().parse_args(argv)
    if args.config is not None:
        config = load_three_ways_config(
            args.config,
            smoke=bool(args.smoke),
            per_class=args.per_class,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            device=args.device,
            precision=args.precision,
            download=not args.no_download,
            data_root=args.data_root,
        )
    else:
        config = ThreeWaysConfig(
            smoke=bool(args.smoke),
            per_class=args.per_class,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            seed=args.seed,
            device=args.device,
            precision=args.precision,
            download=not args.no_download,
            data_root=args.data_root,
        )
    result = run_three_ways(config, out_dir=args.out, console=True)

    print()
    print(f"Hand colour rule : {result.rule_accuracy:.1%}")
    print(f"Logistic regress.: {result.classical['logistic_regression']:.1%}")
    print(f"Linear SVM       : {result.classical['svm']:.1%}")
    print(
        f"Small MLP        : {result.mlp_result.val_accuracy:.1%} "
        f"({result.mlp_result.seconds:.2f} s, {result.mlp_result.precision})"
    )
    print(f"Device           : {result.mlp_result.device}")
    print(f"Run dir  : {result.run_dir}")
    print(f"Chart    : {result.comparison_chart}")
    print(f"Curves   : {result.curves_chart}")
    print(f"Diagram  : {result.diagram_chart}")
    print(f"Findings : {result.findings_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
