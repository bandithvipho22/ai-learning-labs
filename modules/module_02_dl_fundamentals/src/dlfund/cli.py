"""Command line interface for the deep-learning fundamentals labs.

Verbs:

``compare``
    Train MLP, CNN, GRU and tiny ViT on the same five-class split.
``smoke``
    Synthetic data, tiny batches, one epoch; the CI and CPU path.
``params``
    Print parameter counts and an optional torchinfo summary.

Examples::

    python -m dlfund.cli compare --epochs 3
    python -m dlfund.cli compare --epochs 3 --simulate-8gb
    python -m dlfund.cli smoke
    python -m dlfund.cli params --model cnn
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from labkit import (
    get_device,
    load_yaml,
    peak_memory_gb,
    simulate_memory_limit,
    write_run_summary,
)

from dlfund.count import count_parameters, format_parameter_table, model_summary, parameter_table
from dlfund.data import batch_arrays, make_arrays, make_loaders
from dlfund.models import MODEL_NAMES, build_model
from dlfund.train import probe_batch_size, train_model
from dlfund.viz import plot_comparison

LOGGER = logging.getLogger("dlfund")
LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"
MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "compare.yaml"
SMOKE_CONFIG = MODULE_ROOT / "configs" / "smoke.yaml"

COMPARISON_COLUMNS = (
    "architecture",
    "parameters",
    "seconds",
    "peak_gpu_memory_gb",
    "val_accuracy",
    "val_loss",
    "device",
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser.

    Returns:
        Configured parser with the three verbs.
    """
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
    compare.add_argument("--out", default=None, help="Output folder.")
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
    smoke.add_argument("--out", default=None, help="Output folder (default outputs/smoke).")

    params = subparsers.add_parser("params", help="Print parameter counts for the four models.")
    params.add_argument(
        "--model",
        choices=list(MODEL_NAMES),
        default=None,
        help="Show one model; default shows all four.",
    )
    params.add_argument("--no-torchinfo", action="store_true", help="Use only the built-in table.")
    return parser


def _config_value(config: dict[str, Any], *keys: str, default: Any) -> Any:
    """Read a nested config value with a default."""
    value: Any = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def _load_config(path: str | Path | None, smoke: bool) -> dict[str, Any]:
    """Read a config, choosing the smoke defaults when asked.

    Args:
        path: Explicit config path, or ``None``.
        smoke: Use ``configs/smoke.yaml`` when no path is given.

    Returns:
        Parsed mapping, or an empty dictionary if the file is missing.
    """
    chosen = Path(path) if path else (SMOKE_CONFIG if smoke else DEFAULT_CONFIG)
    if not chosen.exists():
        LOGGER.warning("Config %s not found; using built-in defaults.", chosen)
        return {}
    return load_yaml(chosen)


def _prepare_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve command-line flags and config defaults into one plan."""
    smoke = bool(getattr(args, "smoke", False))
    config = _load_config(getattr(args, "config", None), smoke)
    per_class = getattr(args, "per_class", None)
    if per_class is None:
        per_class = int(_config_value(config, "data", "per_class", default=30 if smoke else 1000))
    if smoke:
        per_class = min(per_class, 30)

    epochs = getattr(args, "epochs", None)
    if epochs is None:
        epochs = int(_config_value(config, "train", "epochs", default=1 if smoke else 3))
    if smoke:
        epochs = min(epochs, 1)

    batch_size = getattr(args, "batch_size", None)
    if batch_size is None:
        batch_size = int(_config_value(config, "data", "batch_size", default=16 if smoke else 32))
    if batch_size > 128:
        raise ValueError("batch_size must stay at or below 128 for the 8 GB budget")
    if smoke:
        batch_size = min(batch_size, 16)

    models = getattr(args, "models", None) or list(
        _config_value(config, "models", default=list(MODEL_NAMES))
    )
    out = getattr(args, "out", None)
    output_dir = (
        Path(out)
        if out
        else MODULE_ROOT
        / str(
            _config_value(
                config, "output_dir", default="outputs/smoke" if smoke else "outputs/lab_2_3"
            )
        )
    )
    data_root = getattr(args, "data_root", None)
    data_folder = (
        Path(data_root)
        if data_root
        else MODULE_ROOT / str(_config_value(config, "data", "root", default="data"))
    )
    download = bool(_config_value(config, "data", "download", default=True))
    if smoke or getattr(args, "no_download", False):
        download = False

    return {
        "smoke": smoke,
        "per_class": per_class,
        "epochs": epochs,
        "batch_size": batch_size,
        "models": models,
        "output_dir": output_dir,
        "data_root": data_folder,
        "download": download,
        "image_size": int(_config_value(config, "data", "image_size", default=32)),
        "learning_rate": float(_config_value(config, "train", "learning_rate", default=1e-3)),
        "device": getattr(args, "device", None),
    }


def _row_to_text(rows: list[dict[str, Any]]) -> str:
    """Format comparison rows as a fixed-width table."""
    headers = ("Model", "Params", "Seconds", "Peak GPU GB", "Val accuracy")
    body = [
        (
            str(row["architecture"]).upper(),
            f"{int(row['parameters']):,}",
            f"{float(row['seconds']):.2f}",
            "n/a" if row["peak_gpu_memory_gb"] is None else f"{row['peak_gpu_memory_gb']:.3f}",
            f"{float(row['val_accuracy']):.1%}",
        )
        for row in rows
    ]
    widths = [len(head) for head in headers]
    for line in body:
        widths = [max(width, len(value)) for width, value in zip(widths, line, strict=True)]

    def render(values: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(values, widths, strict=True))

    lines = [render(headers), "  ".join("-" * width for width in widths)]
    lines.extend(render(line) for line in body)
    return "\n".join(lines)


def write_comparison_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write the comparison rows as CSV.

    Args:
        rows: One dictionary per architecture.
        path: Destination CSV path.

    Returns:
        The written path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COMPARISON_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: ("" if row[key] is None else row[key]) for key in COMPARISON_COLUMNS}
            )
    return path


def write_when_to_use(path: Path, rows: list[dict[str, Any]], source: str, epochs: int) -> Path:
    """Write the generated architecture guide with measured numbers.

    Args:
        path: Destination markdown path.
        rows: Comparison rows.
        source: ``"synthetic"`` or ``"cifar10"``.
        epochs: Epochs used for each model.

    Returns:
        The written path.
    """
    lines = [
        "# When to use which architecture",
        "",
        f"Same five-class {source} split, {epochs} epoch(s) per model. "
        "All four models are deliberately tiny: each has fewer than 2,000,000 parameters.",
        "",
        "| Architecture | Parameters | Seconds | Peak GPU memory | Validation accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        memory = (
            "n/a (CPU)"
            if row["peak_gpu_memory_gb"] is None
            else f"{row['peak_gpu_memory_gb']:.3f} GB"
        )
        lines.append(
            f"| {str(row['architecture']).upper()} | {int(row['parameters']):,} | "
            f"{float(row['seconds']):.2f} | {memory} | {float(row['val_accuracy']):.1%} |"
        )
    best = max(rows, key=lambda row: float(row["val_accuracy"]))
    lines.extend(
        [
            "",
            "## Choosing in practice",
            "",
            f"- **On this run, {str(best['architecture']).upper()} had the best validation accuracy.** "
            "A tiny synthetic split is a smoke test, not a benchmark; confirm on real data.",
            "- **CNN** is the default for images. Small filters are reused everywhere, so it learns "
            "edges and textures with far fewer weights than an MLP. Start here for image tasks.",
            "- **MLP** is the simplest baseline and fine for tabular data or a classifier head. "
            "Flattening an image throws away which pixel is next to which.",
            "- **GRU** (or an LSTM) suits ordered data such as time series and text. Treating image "
            "rows as a sequence technically works but ignores the 2-D neighbourhood.",
            "- **Vision Transformer** looks at every patch with attention. It shines with large "
            "datasets and long training; a tiny ViT often loses to a CNN on small data.",
            "- Add complexity only when a simpler baseline's error justifies it. Measure seconds, "
            "memory and accuracy together, not accuracy alone.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "python -m dlfund.cli compare --epochs 3",
            "python -m dlfund.cli compare --epochs 3 --simulate-8gb",
            "python -m dlfund.cli smoke",
            "```",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run_comparison(plan: dict[str, Any]) -> int:
    """Execute one comparison described by a resolved plan."""
    device = get_device(plan["device"]) if plan["device"] else get_device()
    LOGGER.info("Using device %s", device)
    data = make_arrays(
        data_root=plan["data_root"],
        smoke=plan["smoke"],
        image_size=plan["image_size"],
        per_class=plan["per_class"],
        seed=42,
        download=plan["download"],
    )
    print(
        f"Data: {data.source}, {len(data.x_train)} train / {len(data.x_val)} val, "
        f"classes={data.class_names}"
    )
    output_dir: Path = plan["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for name in plan["models"]:
        print(f"\nTraining {name.upper()} ...")
        model = build_model(name, num_classes=data.num_classes, image_size=data.image_size)
        parameters = count_parameters(model)
        if parameters > 2_000_000:
            raise ValueError(f"{name} has {parameters:,} parameters; the lab limit is 2,000,000")

        images, labels = batch_arrays(data, batch_size=plan["batch_size"])
        batch_size = probe_batch_size(
            model,
            images,
            labels,
            device=device,
            start=plan["batch_size"],
            min_batch=min(4, plan["batch_size"]),
        )
        train_loader, val_loader = make_loaders(data, batch_size=batch_size, num_workers=0, seed=42)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        result = train_model(
            model,
            train_loader,
            val_loader,
            epochs=plan["epochs"],
            learning_rate=plan["learning_rate"],
            device=device,
            seed=42,
        )
        memory = peak_memory_gb() if torch.cuda.is_available() else None
        row = {
            "architecture": name,
            "parameters": parameters,
            "seconds": result.seconds,
            "peak_gpu_memory_gb": memory,
            "val_accuracy": result.val_accuracy,
            "val_loss": result.val_loss,
            "device": result.device,
        }
        rows.append(row)
        write_run_summary(
            output_dir / name,
            device=result.device,
            gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            peak_memory_gb=memory,
            batch_size=batch_size,
            image_size=data.image_size,
            epochs=plan["epochs"],
            seconds=result.seconds,
            metrics={
                "val_accuracy": result.val_accuracy,
                "val_loss": result.val_loss,
                "history": result.history,
            },
            extra={
                "architecture": name,
                "parameters": parameters,
                "data_source": data.source,
                "classes": data.class_names,
            },
        )
        print(
            f"  {parameters:,} params, {result.seconds:.2f}s, "
            f"val accuracy {result.val_accuracy:.1%}, peak {memory if memory is not None else 'n/a'}"
        )

    csv_path = write_comparison_csv(rows, output_dir / "comparison.csv")
    json_path = output_dir / "comparison.json"
    json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    chart_path = plot_comparison(
        [str(row["architecture"]).upper() for row in rows],
        [float(row["val_accuracy"]) for row in rows],
        output_dir / "accuracy.png",
        title=f"Four tiny architectures, same five-class split ({data.source})",
    )
    guide_path = write_when_to_use(
        output_dir / "when-to-use-what.md", rows, data.source, plan["epochs"]
    )

    print()
    print(_row_to_text(rows))
    print()
    print(f"CSV      : {csv_path}")
    print(f"JSON     : {json_path}")
    print(f"Chart    : {chart_path}")
    print(f"Guide    : {guide_path}")
    return 0


def _command_compare(args: argparse.Namespace) -> int:
    """Run the compare verb."""
    if args.simulate_8gb:
        fraction = simulate_memory_limit(8.0)
        print(f"Simulating an 8 GB GPU (memory fraction {fraction}).")
    try:
        plan = _prepare_plan(args)
    except ValueError as exc:
        print(f"ERROR {exc}")
        return 2
    return _run_comparison(plan)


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
    """Run the CLI.

    Args:
        argv: Optional argument list, mainly for tests.

    Returns:
        Process exit code.
    """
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
