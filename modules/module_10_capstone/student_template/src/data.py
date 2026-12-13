"""STUDENT TEMPLATE — build the dataset and the DataLoaders.

Your job:
1. Decide your task and classes (see docs/PROJECT_IDEAS.md).
2. Build or download an ImageFolder dataset with train/val/test splits.
3. Write ``build_transforms``, ``prepare_dataset``, ``make_datasets`` and
   ``make_loaders``.
4. Keep the smoke path synthetic and offline: tests must never download.

Hints:
- ``labkit.make_synthetic_imagefolder(root, classes, per_class, size, seed)``
  writes ``root/train|val|test/<class>/*.png``.
- Use ``torchvision.datasets.ImageFolder`` and two transform pipelines: random
  augmentation for training, resize + centre crop for validation and test.
- Windows: default ``num_workers=0``.

The reference solution is in ``../reference_project/src/data.py``; read it after
you have tried your own version.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils import apply_smoke_overrides, load_config, seed_everything

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")


def build_transforms(
    image_size: int = 224,
    train: bool = False,
    augment: bool = True,
) -> transforms.Compose:
    """Return the image pipeline for training or evaluation.

    Args:
        image_size: Square output size.
        train: Use augmentation when true.
        augment: Allow turning augmentation off for a deterministic test.

    Returns:
        A ``torchvision`` transform composition.

    TODO: training needs at least a resize, a random crop or flip, ToTensor and
    Normalize. Evaluation must not be random. Document the mean and std you use.
    """
    raise NotImplementedError("TODO: implement build_transforms in src/data.py")


def prepare_dataset(
    config: dict[str, Any],
    force: bool = False,
    download: bool | None = None,
) -> dict[str, Any]:
    """Create the ImageFolder dataset described by ``config``.

    Returns a dictionary with ``root``, ``classes``, ``counts`` and ``source``.

    TODO: support two sources: ``synthetic`` (offline, used by tests and smoke)
    and your real dataset. Never download when ``download`` is false.
    """
    raise NotImplementedError("TODO: implement prepare_dataset in src/data.py")


def ensure_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Prepare the dataset only when it is missing."""
    raise NotImplementedError("TODO: implement ensure_dataset in src/data.py")


def dataset_counts(root: str | Path) -> dict[str, dict[str, int]]:
    """Count images in ``<root>/<split>/<class>/`` folders."""
    raise NotImplementedError("TODO: implement dataset_counts in src/data.py")


def dataset_summary(config: dict[str, Any]) -> dict[str, Any]:
    """Return split sizes, class names and the total image count."""
    raise NotImplementedError("TODO: implement dataset_summary in src/data.py")


def make_datasets(config: dict[str, Any]) -> tuple[dict[str, Dataset], list[str]]:
    """Create train, validation and test datasets and return the class names.

    TODO: verify that all splits have the same class-to-index mapping.
    """
    raise NotImplementedError("TODO: implement make_datasets in src/data.py")


def make_loaders(
    built: dict[str, Dataset],
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Wrap the datasets in DataLoaders, shuffling only the training split."""
    raise NotImplementedError("TODO: implement make_loaders in src/data.py")


def build_loaders(
    config: dict[str, Any],
) -> tuple[dict[str, DataLoader], list[str], dict[str, dict[str, int]]]:
    """Convenience wrapper used by training and evaluation."""
    raise NotImplementedError("TODO: implement build_loaders in src/data.py")


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for ``python -m src.data``."""
    parser = argparse.ArgumentParser(description="Build your project dataset.")
    parser.add_argument("--config", default="configs/smoke.yaml", help="YAML configuration file.")
    parser.add_argument("--smoke", action="store_true", help="Offline synthetic fixture.")
    parser.add_argument("--force", action="store_true", help="Rebuild an existing dataset.")
    parser.add_argument("--no-download", action="store_true", help="Never download.")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run dataset preparation and print a short summary.

    TODO: keep this entry point. ``make data`` calls it.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    seed_everything(int(config.get("seed", 42)))
    summary = prepare_dataset(config, force=args.force, download=not args.no_download)
    print(f"Dataset : {summary['root']}")
    print(f"Classes : {', '.join(summary['classes'])}")
    print(f"Counts  : {summary['counts']}")
    return summary


if __name__ == "__main__":
    main()
