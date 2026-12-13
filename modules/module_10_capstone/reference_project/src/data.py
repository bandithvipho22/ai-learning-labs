"""Build the dataset and the three DataLoaders (train, validation, test).

The project uses the standard ``ImageFolder`` layout::

    data/pets_mini/train/cat/cat_0001.jpg
    data/pets_mini/train/dog/dog_0001.jpg
    data/pets_mini/val/cat/cat_0001.jpg
    data/pets_mini/test/cat/cat_0001.jpg

``--smoke`` swaps the real dataset for deterministic synthetic images created
by :func:`labkit.make_synthetic_imagefolder`. Tests and CI use that path, so no
test ever downloads data.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import labkit
import torch
from labkit.data import prepare_pets_mini
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_smoke_overrides,
    ensure_dir,
    load_config,
    project_path,
    seed_everything,
    utc_now,
    write_json,
)

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")


def build_transforms(
    image_size: int = 224,
    train: bool = False,
    augment: bool = True,
) -> transforms.Compose:
    """Build the image pipeline used for training and evaluation.

    Evaluation uses resize and a centre crop only. Training adds mild,
    label-preserving augmentation. The normalisation values are ImageNet's,
    because both models start from ImageNet-style features.

    Args:
        image_size: Square output size in pixels.
        train: Use the training pipeline when true.
        augment: Add random crops, flips, rotation and colour jitter.

    Returns:
        A ``torchvision`` transform composition.
    """
    if image_size < 32:
        raise ValueError("image_size must be at least 32")
    if not train:
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    head: list[Any] = [transforms.Resize(int(image_size * 1.15))]
    if augment:
        head.extend(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(12),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
            ]
        )
    else:
        head.extend([transforms.Resize(image_size), transforms.CenterCrop(image_size)])
    head.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(head)


def prepare_dataset(
    config: dict[str, Any],
    force: bool = False,
    download: bool | None = None,
) -> dict[str, Any]:
    """Create the ImageFolder dataset described by ``config``.

    Args:
        config: Resolved project configuration.
        force: Rebuild the folder even when it already exists.
        download: Override the ``data.download`` setting. ``False`` guarantees
            that nothing is downloaded.

    Returns:
        Dictionary with ``root``, ``classes``, ``counts``, ``source`` and
        ``created_utc``.
    """
    data_cfg = config["data"]
    source = str(data_cfg.get("source", "pets_mini"))
    classes = list(data_cfg.get("classes", ["cat", "dog"]))
    root = project_path(str(data_cfg["root"]))
    summary_path = root.parent / f"{root.name}_summary.json"

    if root.joinpath("train").exists() and not force:
        summary = {
            "root": str(root),
            "source": source,
            "classes": classes,
            "counts": dataset_counts(root),
            "created_utc": utc_now(),
            "reused": True,
        }
        LOGGER.info("Reusing dataset at %s", root)
        return summary

    ensure_dir(root.parent)
    seed = int(config.get("seed", 42))
    if source == "synthetic":
        generated = labkit.make_synthetic_imagefolder(
            root=root,
            classes=classes,
            per_class=int(data_cfg.get("per_class", 200)),
            size=int(data_cfg.get("synthetic_size", 96)),
            seed=seed,
        )
        summary = {
            "root": str(root),
            "source": "synthetic",
            "classes": list(generated["classes"]),
            "counts": generated["counts"],
            "created_utc": utc_now(),
            "reused": False,
        }
    elif source in {"pets_mini", "pets"}:
        allow_download = bool(data_cfg.get("download", True)) if download is None else download
        if not allow_download and not root.joinpath("train").exists():
            raise FileNotFoundError(
                f"{root} is missing and downloads are disabled. "
                "Run `python -m src.data` with a network connection, or use --smoke."
            )
        generated = prepare_pets_mini(
            dest=root,
            per_class=int(data_cfg.get("per_class", 200)),
            classes=classes,
            download=allow_download,
            seed=seed,
        )
        summary = {
            "root": str(root),
            "source": "pets_mini",
            "classes": list(generated["classes"]),
            "counts": generated["counts"],
            "created_utc": utc_now(),
            "reused": False,
        }
    else:
        raise ValueError(f"Unknown data.source: {source!r}. Use 'synthetic' or 'pets_mini'.")

    write_json(summary_path, summary)
    LOGGER.info("Dataset ready at %s", root)
    return summary


def ensure_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Prepare the dataset only when the split folders are missing."""
    root = project_path(str(config["data"]["root"]))
    if root.joinpath("train").exists():
        return prepare_dataset(config)
    return prepare_dataset(config)


def dataset_counts(root: str | Path) -> dict[str, dict[str, int]]:
    """Count images in ``<root>/<split>/<class>/`` folders.

    Args:
        root: Dataset root with train, val and test folders.

    Returns:
        Mapping ``split -> class -> count``. Missing splits are empty.
    """
    base = Path(root)
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_dir = base / split
        split_counts: dict[str, int] = {}
        if split_dir.exists():
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                split_counts[class_dir.name] = sum(
                    1 for item in class_dir.rglob("*") if item.suffix.lower() in allowed
                )
        counts[split] = split_counts
    return counts


def dataset_summary(config: dict[str, Any]) -> dict[str, Any]:
    """Return split sizes, class names and the total image count."""
    root = project_path(str(config["data"]["root"]))
    counts = dataset_counts(root)
    totals = {split: sum(values.values()) for split, values in counts.items()}
    return {
        "root": str(root),
        "source": config["data"].get("source"),
        "classes": list(config["data"].get("classes", [])),
        "counts": counts,
        "totals": totals,
        "total_images": sum(totals.values()),
    }


def make_datasets(config: dict[str, Any]) -> tuple[dict[str, Dataset], list[str]]:
    """Create train, validation and test ``ImageFolder`` datasets.

    Args:
        config: Resolved project configuration.

    Returns:
        Tuple of ``datasets`` (split -> dataset) and the class-name list.

    Raises:
        FileNotFoundError: If a split folder is missing.
        ValueError: If the splits disagree about class names.
    """
    data_cfg = config["data"]
    root = project_path(str(data_cfg["root"]))
    image_size = int(data_cfg.get("image_size", 224))
    augment = bool(config.get("train", {}).get("augment", True))

    built: dict[str, Dataset] = {}
    for split in SPLITS:
        folder = root / split
        if not folder.exists():
            raise FileNotFoundError(
                f"Missing split folder {folder}. Run `python -m src.data --config <file>` first."
            )
        built[split] = datasets.ImageFolder(
            folder,
            transform=build_transforms(image_size, train=split == "train", augment=augment),
        )

    train_dataset = built["train"]
    if not isinstance(train_dataset, datasets.ImageFolder):
        raise TypeError("Expected an ImageFolder dataset")
    classes = list(train_dataset.classes)
    for split, dataset in built.items():
        if isinstance(dataset, datasets.ImageFolder) and dataset.classes != classes:
            raise ValueError(f"{split} has classes {dataset.classes}, expected {classes}")
    return built, classes


def make_loaders(
    built: dict[str, Dataset],
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Wrap the datasets in DataLoaders.

    ``num_workers=0`` is the safe Windows default. Pass a larger number only
    inside an ``if __name__ == "__main__":`` block.

    Args:
        built: Mapping returned by :func:`make_datasets`.
        batch_size: Images per batch.
        num_workers: Worker processes.
        seed: Seed for the training shuffle generator.

    Returns:
        Mapping ``split -> DataLoader``.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    loaders: dict[str, DataLoader] = {}
    for split, dataset in built.items():
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if split == "train" else None,
            persistent_workers=num_workers > 0,
        )
    return loaders


def build_loaders(
    config: dict[str, Any],
) -> tuple[dict[str, DataLoader], list[str], dict[str, dict[str, int]]]:
    """Convenience wrapper used by training, evaluation and tests.

    Args:
        config: Resolved project configuration.

    Returns:
        Tuple of loaders, class names and per-split counts.
    """
    built, classes = make_datasets(config)
    train_cfg = config.get("train", {})
    loaders = make_loaders(
        built,
        batch_size=int(train_cfg.get("batch_size", 32)),
        num_workers=int(train_cfg.get("num_workers", 0)),
        seed=int(config.get("seed", 42)),
    )
    counts = dataset_counts(project_path(str(config["data"]["root"])))
    return loaders, classes, counts


def sample_paths(config: dict[str, Any], split: str = "train", limit: int = 8) -> list[Path]:
    """Return up to ``limit`` image paths from one split, sorted by class.

    Args:
        config: Resolved project configuration.
        split: ``train``, ``val`` or ``test``.
        limit: Maximum number of paths.

    Returns:
        Existing image paths. The list may be shorter than ``limit``.
    """
    root = project_path(str(config["data"]["root"])) / split
    if not root.exists():
        return []
    paths = sorted(path for path in root.rglob("*") if path.suffix.lower() in {".png", ".jpg"})
    return paths[:limit]


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for ``python -m src.data``."""
    parser = argparse.ArgumentParser(
        description="Build the pet dataset (or the synthetic smoke set)."
    )
    parser.add_argument(
        "--config", default="configs/smallcnn.yaml", help="YAML configuration file."
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Use synthetic 64 px images, no download."
    )
    parser.add_argument("--force", action="store_true", help="Rebuild an existing dataset folder.")
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Never download; fail with a clear message when data is missing.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run dataset preparation and print a short summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    seed_everything(int(config.get("seed", 42)))
    summary = prepare_dataset(config, force=args.force, download=not args.no_download)

    print(f"Dataset : {summary['root']}")
    print(f"Source  : {summary['source']}")
    print(f"Classes : {', '.join(summary['classes'])}")
    for split in SPLITS:
        values = summary["counts"].get(split, {})
        total = sum(values.values())
        detail = ", ".join(f"{name} {count}" for name, count in values.items())
        print(f"{split:5s}  : {total:4d}  ({detail})")
    return summary


if __name__ == "__main__":
    main()
