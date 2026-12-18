"""Train a tiny image classifier and export it for the API (CLI over ``serving.train``)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from labkit import load_yaml
from serving.train import train_and_export

MODULE_ROOT = Path(__file__).resolve().parents[2]


def _resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (MODULE_ROOT / candidate)


def main() -> int:
    """Train, evaluate and export the checkpoint and metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="synthetic data, one epoch, CPU")
    parser.add_argument("--data", default=None, help="ImageFolder root (default: data/pets_mini)")
    parser.add_argument("--out", default=None, help="export folder")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--config", default=str(MODULE_ROOT / "configs" / "train.yaml"))
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--architecture", default=None, choices=("small_cnn", "resnet18"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="cpu, cuda or mps")
    parser.add_argument(
        "--download", action="store_true", help="build data/pets_mini with torchvision"
    )
    parser.add_argument(
        "--per-class", type=int, default=None, help="images per class when downloading"
    )
    parser.add_argument("--simulate-8gb", action="store_true")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument(
        "--limit-batches", type=int, default=None, help="debug: stop each epoch early"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config_file = _resolve(args.config)
    config = load_yaml(config_file) if config_file.exists() else {}
    section = config.get("smoke" if args.smoke else "full", {})

    data_dir = (
        _resolve(args.data)
        if args.data
        else _resolve(section.get("data", "data/smoke_dataset" if args.smoke else "data/pets_mini"))
    )
    out_dir = (
        _resolve(args.out)
        if args.out
        else (MODULE_ROOT / "outputs" / ("smoke_model" if args.smoke else "model"))
    )

    try:
        result = train_and_export(
            data_dir=data_dir,
            out_dir=out_dir,
            download_root=MODULE_ROOT / "data",
            smoke=bool(args.smoke),
            download=bool(args.download),
            per_class=args.per_class
            if args.per_class is not None
            else int(section.get("per_class", 200)),
            architecture=args.architecture or str(section.get("architecture", "small_cnn")),
            image_size=args.image_size or int(section.get("image_size", 64 if args.smoke else 160)),
            epochs=args.epochs or int(section.get("epochs", 1 if args.smoke else 3)),
            batch_size=args.batch_size or int(section.get("batch_size", 8 if args.smoke else 32)),
            learning_rate=(
                args.learning_rate
                if args.learning_rate is not None
                else float(section.get("learning_rate", 1e-3))
            ),
            seed=args.seed if args.seed is not None else int(section.get("seed", 42)),
            device_name=args.device,
            simulate_8gb=bool(args.simulate_8gb),
            version=args.version,
            limit_batches=args.limit_batches,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    metrics = result["metrics"]
    print("Training complete")
    print(f"  classes:   {result['classes']}")
    print(f"  val acc:   {metrics['best_val_accuracy']:.2%}")
    print(f"  test acc:  {metrics['test_accuracy']:.2%}")
    print(f"  seconds:   {result['seconds']:.1f}")
    print(f"  checkpoint:{result['checkpoint']}")
    print(f"  metadata:  {result['meta']}")
    print(f"  summary:   {result['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
