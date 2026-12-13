"""Datasets and data loaders for the CNN labs.

Three sources are supported:

* ``synthetic`` - generated images written by ``labkit.make_synthetic_imagefolder``.
  Tests and smoke runs use this and never touch the network.
* ``cifar10`` - torchvision CIFAR-10, optionally resized. Downloading is off by
  default and only happens when the YAML says ``download: true``.
* ``imagefolder`` - an existing ``root/train``, ``root/val`` and ``root/test``
  folder tree.

All transforms use ``torchvision.transforms.v2``. Windows defaults to
``num_workers=0`` because worker processes can freeze scripts that do not guard
their entry point.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from labkit import make_synthetic_imagefolder
from labkit.data import make_synthetic_image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

from cnnlab.config import DataConfig
from cnnlab.models import build_transforms

logger = logging.getLogger(__name__)


@dataclass
class DatasetBundle:
    """The three splits plus class names and provenance.

    Attributes:
        train: Training dataset.
        val: Validation dataset.
        test: Test dataset.
        class_names: Class folder names in index order.
        source: Data source name.
        root: Dataset root used to build the splits.
    """

    train: Dataset[Any]
    val: Dataset[Any]
    test: Dataset[Any]
    class_names: list[str]
    source: str
    root: str

    @property
    def num_classes(self) -> int:
        """Number of classes in the target task."""
        return len(self.class_names)


class TransformSubset(Dataset[Any]):
    """Apply one transform lazily to a subset of a base dataset.

    ``torchvision`` datasets bake a transform into the dataset at construction
    time. To reuse one CIFAR download with different train and evaluation
    transforms we build it without a transform and wrap index lists here.

    Args:
        base: Source dataset returning PIL images and labels.
        indices: Positions in ``base`` that belong to this split.
        transform: Transform applied to every image.
    """

    def __init__(self, base: Dataset[Any], indices: list[int], transform: Any) -> None:
        self.base = base
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        image, label = self.base[self.indices[index]]
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)


def resolve_num_workers(config: DataConfig) -> int:
    """Return the configured worker count with a safe Windows default.

    Args:
        config: Data configuration.

    Returns:
        ``0`` on Windows unless the YAML explicitly asks for more, otherwise
        ``min(4, cpu_count)``.
    """
    if config.num_workers is not None:
        return config.num_workers
    if sys.platform.startswith("win"):
        return 0
    return min(4, os.cpu_count() or 1)


def _synthetic_bundle(config: DataConfig, train_tf: Any, eval_tf: Any) -> DatasetBundle:
    classes = config.classes or ["cat", "dog", "bird"]
    per_class = config.per_class or 12
    if per_class < 3:
        raise ValueError("synthetic data needs per_class >= 3")
    generated = make_synthetic_imagefolder(
        config.root,
        classes=classes,
        per_class=per_class,
        size=max(48, config.image_size),
        splits=(0.7, 0.15, 0.15),
        seed=config.seed,
    )
    root = Path(generated["root"])
    train = datasets.ImageFolder(root / "train", transform=train_tf)
    val = datasets.ImageFolder(root / "val", transform=eval_tf)
    test = datasets.ImageFolder(root / "test", transform=eval_tf)
    return DatasetBundle(
        train=train,
        val=val,
        test=test,
        class_names=list(train.classes),
        source="synthetic",
        root=str(root),
    )


def _balanced_indices(
    targets: list[int],
    classes: list[int],
    per_class: int | None,
    rng: torch.Generator,
) -> list[int]:
    """Choose a balanced subset of indices, optionally capped per class."""
    by_class: dict[int, list[int]] = {class_id: [] for class_id in classes}
    for index, target in enumerate(targets):
        if target in by_class:
            by_class[target].append(index)
    chosen: list[int] = []
    for class_id in classes:
        items = by_class[class_id]
        order = torch.randperm(len(items), generator=rng).tolist()
        shuffled = [items[position] for position in order]
        chosen.extend(shuffled[:per_class] if per_class else shuffled)
    return chosen


def _cifar_bundle(config: DataConfig, train_tf: Any, eval_tf: Any) -> DatasetBundle:
    root = Path(config.root)
    try:
        train_base = datasets.CIFAR10(
            root=str(root), train=True, download=config.download, transform=None
        )
        test_base = datasets.CIFAR10(
            root=str(root), train=False, download=config.download, transform=None
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"CIFAR-10 is not available under {root}. Run once with "
            "`download: true` or use the synthetic smoke config."
        ) from exc

    rng = torch.Generator().manual_seed(config.seed)
    classes = list(range(len(train_base.classes)))
    train_pool = _balanced_indices(list(train_base.targets), classes, config.per_class, rng)
    test_cap = config.per_class if config.per_class is None else max(1, config.per_class // 5)
    test_pool = _balanced_indices(list(test_base.targets), classes, test_cap, rng)

    order = torch.randperm(len(train_pool), generator=rng).tolist()
    shuffled = [train_pool[position] for position in order]
    n_val = max(1, int(len(shuffled) * config.val_fraction))
    val_indices = shuffled[:n_val]
    train_indices = shuffled[n_val:]

    train = TransformSubset(train_base, train_indices, train_tf)
    val = TransformSubset(train_base, val_indices, eval_tf)
    test = TransformSubset(test_base, test_pool, eval_tf)
    logger.info(
        "CIFAR-10: %d train, %d val, %d test images across %d classes",
        len(train),
        len(val),
        len(test),
        len(classes),
    )
    return DatasetBundle(
        train=train,
        val=val,
        test=test,
        class_names=list(train_base.classes),
        source="cifar10",
        root=str(root),
    )


def _folder_dataset(root: Path, split: str, transform: Any) -> datasets.ImageFolder:
    folder = root / split
    if not folder.is_dir():
        raise FileNotFoundError(
            f"ImageFolder split not found: {folder}. Expected root/train, root/val and root/test."
        )
    return datasets.ImageFolder(folder, transform=transform)


def _imagefolder_bundle(config: DataConfig, train_tf: Any, eval_tf: Any) -> DatasetBundle:
    root = Path(config.root)
    train = _folder_dataset(root, "train", train_tf)
    val = _folder_dataset(root, "val", eval_tf)
    test = _folder_dataset(root, "test", eval_tf)
    return DatasetBundle(
        train=train,
        val=val,
        test=test,
        class_names=list(train.classes),
        source="imagefolder",
        root=str(root),
    )


def build_datasets(config: DataConfig, model_name: str, pretrained: bool) -> DatasetBundle:
    """Build train, validation and test datasets for one config.

    Args:
        config: Data configuration.
        model_name: Model family, used for normalisation statistics.
        pretrained: Use pretrained preprocessing when true.

    Returns:
        A :class:`DatasetBundle`.

    Raises:
        ValueError: For an unknown data source.
    """
    train_tf = build_transforms(model_name, config.image_size, train=True, pretrained=pretrained)
    eval_tf = build_transforms(model_name, config.image_size, train=False, pretrained=pretrained)
    if config.source == "synthetic":
        return _synthetic_bundle(config, train_tf, eval_tf)
    if config.source == "cifar10":
        return _cifar_bundle(config, train_tf, eval_tf)
    if config.source == "imagefolder":
        return _imagefolder_bundle(config, train_tf, eval_tf)
    raise ValueError(f"unknown data source {config.source!r}")


def imagefolder_bundle(
    root: str | Path,
    image_size: int = 32,
    *,
    model_name: str = "small_cnn",
    pretrained: bool = False,
) -> DatasetBundle:
    """Load an existing ``root/train|val|test`` folder tree.

    This small helper is used by the lab scripts, which generate synthetic
    folders directly instead of going through a YAML config.

    Args:
        root: Folder containing ``train``, ``val`` and ``test``.
        image_size: Square resize target.
        model_name: Model family for normalisation.
        pretrained: Use pretrained preprocessing when true.

    Returns:
        A :class:`DatasetBundle`.
    """
    config = DataConfig(
        source="imagefolder",
        root=str(root),
        image_size=image_size,
        num_workers=0,
    )
    train_tf = build_transforms(model_name, image_size, train=True, pretrained=pretrained)
    eval_tf = build_transforms(model_name, image_size, train=False, pretrained=pretrained)
    return _imagefolder_bundle(config, train_tf, eval_tf)


def make_loader(
    dataset: Dataset[Any],
    batch_size: int,
    *,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> DataLoader[Any]:
    """Build one deterministic DataLoader.

    Args:
        dataset: Dataset to iterate.
        batch_size: Images per batch.
        shuffle: Shuffle each epoch (training only).
        num_workers: Worker processes.
        pin_memory: Pin host memory for faster CUDA copies.
        seed: Shuffle seed.

    Returns:
        A ``DataLoader`` with a seeded generator.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def make_loaders(
    bundle: DatasetBundle,
    batch_size: int,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
) -> dict[str, DataLoader[Any]]:
    """Build train, validation and test loaders.

    Args:
        bundle: The three splits.
        batch_size: Micro-batch size.
        num_workers: Worker processes.
        pin_memory: Only enable this on CUDA.
        seed: Shuffle seed.

    Returns:
        Dictionary with ``train``, ``val`` and ``test`` loaders.
    """
    return {
        "train": make_loader(
            bundle.train,
            batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
        ),
        "val": make_loader(
            bundle.val,
            batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
        ),
        "test": make_loader(
            bundle.test,
            batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=seed,
        ),
    }


def first_batch(loader: DataLoader[Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the first ``(images, labels)`` batch of a loader."""
    images, labels = next(iter(loader))
    return images, labels


def save_example_grid(path: str | Path, classes: list[str] | None = None) -> Path:
    """Write a deterministic 8-image contact sheet for quick debugging.

    Args:
        path: Destination PNG.
        classes: Optional class names; the first three are used.

    Returns:
        The written path.
    """
    from PIL import Image

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    chosen = classes or ["cat", "dog", "bird"]
    tiles = [make_synthetic_image(size=96, class_index=index, seed=index) for index in range(3)]
    widths = [tile.width for tile in tiles]
    sheet = Image.new("RGB", (sum(widths), max(tile.height for tile in tiles)), "white")
    offset = 0
    for tile in tiles:
        sheet.paste(tile, (offset, 0))
        offset += tile.width
    sheet.save(destination)
    logger.info("Wrote example images (%s) to %s", ", ".join(chosen), destination)
    return destination
