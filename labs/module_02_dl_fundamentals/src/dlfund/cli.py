"""Command line interface for the deep-learning fundamentals labs.

Verbs:

``compare``
    Train MLP, CNN, GRU and tiny ViT on the same five-class split.
``smoke``
    Synthetic data, tiny batches, one epoch; the CI and CPU path.
``params``
    Print parameter counts and an optional torchinfo summary.
"""

from __future__ import annotations

import argparse
import logging
import sys

from labkit import PRECISIONS, simulate_memory_limit

from dlfund.architectures import (
    COMPARISON_COLUMNS,
    format_comparison_table,
    load_compare_config,
    run_architecture_comparison,
    write_comparison_csv,
    write_when_to_use,
)
from dlfund.count import count_parameters, format_parameter_table, model_summary, parameter_table
from dlfund.models import MODEL_NAMES, build_model

__all__ = [
    "COMPARISON_COLUMNS",
    "build_parser",
    "main",
    "write_comparison_csv",
    "write_when_to_use",
]

LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with ``compare``, ``smoke`` and ``params`` verbs."""
    parser = argparse.ArgumentParser(
        prog="dlfund.cli",
        description=(
            "Deep-learning fundamentals: compare four tiny architectures, run a "
            "synthetic smoke test, or print parameter counts."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="Show info logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    compare = subparsers.add_parser("compare", help="Train and compare four architectures.")
    compare.add_argument("--config", default=None, help="YAML config path.")
    compare.add_argument("--epochs", type=int, default=None, help="Epochs per model.")
    compare.add_argument("--data-root", default=None, help="Folder for CIFAR-10 or synthetic data.")
    compare.add_argument(
        "--out", default=None, help="Explicit output folder (disables timestamped subfolder)."
    )
    compare.add_argument("--per-class", type=int, default=None, help="Images per class.")
    compare.add_argument("--batch-size", type=int, default=None, help="Batch size (<=128).")
    compare.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_NAMES),
        default=None,
        help="Subset of architectures to run.",
    )
    compare.add_argument("--device", default=None, help="Force 'cpu', 'cuda' or 'mps'.")
    compare.add_argument(
        "--precision",
        choices=list(PRECISIONS),
        default="auto",
        help="Floating-point precision on CUDA (default: auto -> bf16 on Ada/Ampere+, else fp16).",
    )
    compare.add_argument(
        "--smoke",
        action="store_true",
        help="Synthetic five-class data, one epoch, tiny batches.",
    )
    compare.add_argument(
        "--simulate-8gb",
        action="store_true",
        help="Cap CUDA memory as if the GPU had 8 GB.",
    )
    compare.add_argument(
        "--no-download",
        action="store_true",
        help="Never download CIFAR-10; full mode fails clearly if it is missing.",
    )

    smoke = subparsers.add_parser("smoke", help="Synthetic, seconds-long comparison.")
    smoke.add_argument(
        "--out", default=None, help="Output folder (default outputs/smoke/experiment_*)."
    )

    params = subparsers.add_parser("params", help="Print parameter counts for the four models.")
    params.add_argument(
        "--model",
        choices=list(MODEL_NAMES),
        default=None,
        help="Show one model; default shows all four.",
    )
    params.add_argument("--no-torchinfo", action="store_true", help="Use only the built-in table.")
    return parser


def _command_compare(args: argparse.Namespace) -> int:
    """Run the ``compare`` verb."""
    if args.simulate_8gb:
        fraction = simulate_memory_limit(8.0)
        print(f"Simulating an 8 GB GPU (memory fraction {fraction}).")
    try:
        config = load_compare_config(
            args.config,
            smoke=bool(args.smoke),
            epochs=args.epochs,
            per_class=args.per_class,
            batch_size=args.batch_size,
            models=args.models,
            device=args.device,
            precision=getattr(args, "precision", "auto"),
            data_root=args.data_root,
            no_download=bool(args.no_download),
        )
    except ValueError as exc:
        print(f"ERROR {exc}")
        return 2

    result = run_architecture_comparison(config, out_dir=args.out, console=True)
    print()
    print(format_comparison_table(result.rows))
    print()
    print(f"Run dir  : {result.run_dir}")
    print(f"CSV      : {result.csv_path}")
    print(f"JSON     : {result.json_path}")
    print(f"Chart    : {result.accuracy_chart}")
    print(f"Tradeoffs: {result.tradeoffs_chart}")
    print(f"Guide    : {result.guide_path}")
    return 0


def _command_smoke(args: argparse.Namespace) -> int:
    """Run the synthetic smoke comparison."""
    namespace = argparse.Namespace(
        command="compare",
        config=None,
        epochs=1,
        data_root=None,
        out=args.out,
        per_class=20,
        batch_size=16,
        models=None,
        device=None,
        precision="auto",
        smoke=True,
        simulate_8gb=False,
        no_download=True,
    )
    return _command_compare(namespace)


def _command_params(args: argparse.Namespace) -> int:
    """Print parameter counts for one or all models."""
    names = [args.model] if args.model else list(MODEL_NAMES)
    for name in names:
        model = build_model(name)
        total = count_parameters(model)
        print(f"\n=== {name.upper()} - {total:,} parameters ===")
        if args.no_torchinfo:
            print(format_parameter_table(parameter_table(model)))
        else:
            print(model_summary(model))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format=LOG_FORMAT,
    )
    if args.command == "compare":
        return _command_compare(args)
    if args.command == "smoke":
        return _command_smoke(args)
    return _command_params(args)


if __name__ == "__main__":
    sys.exit(main())
