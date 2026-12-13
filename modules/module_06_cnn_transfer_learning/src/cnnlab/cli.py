"""Command line entry point for the ``cnnlab`` package.

Examples::

    python -m cnnlab.cli smoke
    python -m cnnlab.cli train --config configs/resnet18_finetune.yaml
    python -m cnnlab.cli train --config configs/resnet18_finetune.yaml --simulate-8gb
    python -m cnnlab.cli tune --config configs/small_cnn.yaml --trials 8
    python -m cnnlab.cli diagnose --run outputs/smoke
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from cnnlab import train as train_module
from cnnlab import tune as tune_module
from cnnlab.config import load_config, smoke_override

MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SMOKE_CONFIG = MODULE_ROOT / "configs" / "smoke.yaml"
DEFAULT_OUTPUTS = MODULE_ROOT / "outputs"


def _resolve(path: str | Path) -> Path:
    """Resolve a path relative to the module root when it is not absolute."""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return MODULE_ROOT / candidate


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser with all verbs."""
    parser = argparse.ArgumentParser(
        prog="python -m cnnlab.cli",
        description=(
            "Train, tune and diagnose image classifiers. "
            "Smoke mode uses synthetic images and needs no download or GPU."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="show debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    smoke = sub.add_parser("smoke", help="tiny synthetic CPU run, under 3 minutes")
    smoke.add_argument(
        "--config",
        default=str(DEFAULT_SMOKE_CONFIG),
        help="base YAML config (its values are shrunk for smoke mode)",
    )
    smoke.add_argument("--output-dir", default=None, help="parent folder for the run")

    train = sub.add_parser("train", help="train one YAML configuration")
    train.add_argument("--config", required=True, help="experiment YAML")
    train.add_argument("--smoke", action="store_true", help="synthetic CPU smoke run")
    train.add_argument(
        "--simulate-8gb",
        action="store_true",
        help="cap CUDA memory as if the GPU had 8 GB",
    )
    train.add_argument("--device", default=None, help="cpu, cuda, cuda:0 or auto")
    train.add_argument("--epochs", type=int, default=None, help="override epochs")
    train.add_argument("--batch-size", type=int, default=None, help="override batch size")
    train.add_argument("--image-size", type=int, default=None, help="override image size")
    train.add_argument("--run-name", default=None, help="override the run folder name")
    train.add_argument("--output-dir", default=None, help="override the output folder")

    tune = sub.add_parser("tune", help="random search over lr, batch, dropout, weight decay")
    tune.add_argument("--config", required=True, help="base experiment YAML")
    tune.add_argument("--trials", type=int, default=8, help="number of trials (default 8)")
    tune.add_argument("--epochs", type=int, default=None, help="epochs per trial")
    tune.add_argument("--smoke", action="store_true", help="tiny synthetic CPU search")
    tune.add_argument("--device", default=None, help="cpu, cuda or auto")
    tune.add_argument("--seed", type=int, default=42, help="sampling seed")
    tune.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUTS / "tuning"), help="trial log folder"
    )

    diagnose = sub.add_parser("diagnose", help="read history.csv and label the learning curve")
    diagnose.add_argument(
        "--run",
        default=str(DEFAULT_OUTPUTS / "smoke"),
        help="run folder containing history.csv",
    )

    return parser


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _print_summary(result: dict) -> None:
    metrics = result["metrics"]
    print("\nRun complete")
    print(f"  device          : {result['device']}")
    print(f"  run folder      : {result['run_dir']}")
    print(f"  best epoch      : {metrics['best_epoch']}")
    print(f"  validation acc  : {metrics['best_val_accuracy']:.3f}")
    print(f"  test accuracy   : {metrics['test_accuracy']:.3f}")
    print(f"  seconds         : {result['seconds']:.1f}")
    print(f"  peak GPU memory : {result['peak_memory_gb']} GB")
    if "summary_path" in result:
        print(f"  run summary     : {result['summary_path']}")


def _run_smoke(args: argparse.Namespace) -> int:
    config = load_config(_resolve(args.config))
    config = smoke_override(config)
    if args.output_dir is not None:
        import dataclasses

        config = dataclasses.replace(
            config, train=dataclasses.replace(config.train, output_dir=args.output_dir)
        )
    result = train_module.run_training(config, device="cpu")
    _print_summary(result)
    return 0


def _run_train(args: argparse.Namespace) -> int:
    result = train_module.load_and_train(
        _resolve(args.config),
        smoke=args.smoke,
        device=args.device,
        simulate_8gb=args.simulate_8gb,
        epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        run_name=args.run_name,
        output_dir=args.output_dir,
    )
    _print_summary(result)
    return 0


def _run_tune(args: argparse.Namespace) -> int:
    base = load_config(_resolve(args.config))
    rows = tune_module.random_search(
        base,
        trials=args.trials,
        epochs=args.epochs,
        smoke=args.smoke,
        device=args.device or ("cpu" if args.smoke else None),
        output_dir=_resolve(args.output_dir),
        seed=args.seed,
    )
    best = min(
        (row for row in rows if row["val_loss"] != ""),
        key=lambda row: float(row["val_loss"]),
        default=None,
    )
    print(f"\nWrote {len(rows)} trials to {_resolve(args.output_dir) / 'experiments.csv'}")
    if best is not None:
        print(
            "Best trial: "
            f"#{best['trial']} lr={best['lr']:.2e} batch={best['batch_size']} "
            f"dropout={best['dropout']} wd={best['weight_decay']:.1e} "
            f"val_acc={float(best['val_accuracy']):.3f}"
        )
    print(tune_module.describe_trial_space(args.smoke))
    return 0


def _run_diagnose(args: argparse.Namespace) -> int:
    history = tune_module.load_history(_resolve(args.run))
    print(f"Run: {_resolve(args.run)}")
    try:
        diagnosis = tune_module.diagnose_history(history)
    except ValueError as exc:
        print(f"Cannot diagnose yet: {exc}.")
        print(
            "Train for at least two epochs, for example "
            "`python -m cnnlab.cli train --config configs/smoke.yaml --epochs 3`."
        )
        return 0
    print(f"Diagnosis: {diagnosis.label.upper()}")
    print(f"Evidence : {diagnosis.evidence}")
    print(f"Advice   : {diagnosis.advice}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one command.

    Args:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    if args.command == "smoke":
        return _run_smoke(args)
    if args.command == "train":
        return _run_train(args)
    if args.command == "tune":
        return _run_tune(args)
    if args.command == "diagnose":
        return _run_diagnose(args)
    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
