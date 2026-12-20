"""Build the image dataset and the train, validation and test loaders."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
from labkit.data import prepare_pets_mini
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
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
    """Build the image pipeline used for training and evaluation."""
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
    """Create the ImageFolder dataset described by the configuration."""
    data_cfg = config["data"]
    source = str(data_cfg.get("source", "pets_mini"))
    if source != "pets_mini":
        raise ValueError(f"Unknown data.source: {source!r}. Use 'pets_mini'.")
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
    allow_download = bool(data_cfg.get("download", True)) if download is None else download
    if not allow_download and not root.joinpath("train").exists():
        raise FileNotFoundError(
            f"{root} is missing and downloads are disabled. "
            "Run `python -m src.data` with a network connection."
        )
    generated = prepare_pets_mini(
        dest=root,
        download_root=root.parent,
        per_class=int(data_cfg.get("per_class", 200)),
        classes=classes,
        download=allow_download,
        seed=seed,
    )

    summary = {
        "root": str(root),
        "source": source,
        "classes": list(generated["classes"]),
        "counts": generated["counts"],
        "created_utc": utc_now(),
        "reused": False,
    }
    write_json(summary_path, summary)
    LOGGER.info("Dataset ready at %s", root)
    return summary


def ensure_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Prepare the dataset when it is needed."""
    return prepare_dataset(config)


def dataset_counts(root: str | Path) -> dict[str, dict[str, int]]:
    """Count images in each split and class folder."""
    base = Path(root)
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        split_dir = base / split
        split_counts: dict[str, int] = {}
        if split_dir.is_dir():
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
    """Create train, validation and test ImageFolder datasets."""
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
    """Wrap the datasets in data loaders."""
    generator = torch.Generator().manual_seed(seed)
    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0
    loaders: dict[str, DataLoader] = {}
    for split, dataset in built.items():
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
            pin_memory=pin_memory,
            generator=generator if split == "train" else None,
            persistent_workers=persistent_workers,
        )
    return loaders


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser for src.data."""
    parser = argparse.ArgumentParser(description="Build the Oxford-IIIT Pet dataset.")
    parser.add_argument(
        "--config", default="configs/smallcnn.yaml", help="YAML configuration file."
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
