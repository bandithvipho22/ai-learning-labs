"""Dataset helpers: synthetic images for tests, CIFAR-10 subsets, mini pets.

Tests and CI must never download data, so they use
:func:`make_synthetic_imagefolder`. The two ``prepare_*`` functions download
public datasets into a caller-supplied folder and never into the repository.
"""

from __future__ import annotations

import hashlib
import logging
import random
import shutil
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Species ids in Oxford-IIIT Pet ``annotations/list.txt``: 1 = cat, 2 = dog.
PET_SPECIES = {1: "cat", 2: "dog"}


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.
        chunk_size: Read size in bytes.

    Returns:
        Lower-case hexadecimal digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_synthetic_image(
    size: int = 64,
    class_index: int = 0,
    seed: int = 0,
) -> Any:
    """Create one deterministic RGB test image.

    Each class gets a different background colour and shape, so a model can
    learn something and tests can assert that classes are separable.

    Args:
        size: Square image side length in pixels.
        class_index: Class number; colours cycle through a fixed palette.
        seed: Per-image random seed.

    Returns:
        A ``PIL.Image.Image`` in RGB mode.
    """
    from PIL import Image, ImageDraw

    palette = [
        (32, 78, 121),
        (197, 90, 17),
        (112, 173, 71),
        (112, 48, 160),
        (191, 143, 0),
    ]
    background = palette[class_index % len(palette)]
    rng = random.Random(seed * 1009 + class_index)
    image = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(image)

    # A bright shape whose position and size vary, plus mild noise.
    foreground = (
        min(255, background[0] + 120),
        min(255, background[1] + 120),
        min(255, background[2] + 120),
    )
    margin = max(2, size // 8)
    box = (
        rng.randint(margin, size // 3),
        rng.randint(margin, size // 3),
        rng.randint(size // 2, size - margin),
        rng.randint(size // 2, size - margin),
    )
    shape = class_index % 3
    if shape == 0:
        draw.ellipse(box, fill=foreground)
    elif shape == 1:
        draw.rectangle(box, fill=foreground)
    else:
        draw.polygon(
            [(box[0], box[3]), ((box[0] + box[2]) // 2, box[1]), (box[2], box[3])],
            fill=foreground,
        )

    pixels = image.load()
    for y in range(size):
        for x in range(size):
            r, g, b = pixels[x, y]
            jitter = rng.randint(-18, 18)
            pixels[x, y] = (
                max(0, min(255, r + jitter)),
                max(0, min(255, g + jitter)),
                max(0, min(255, b + jitter)),
            )
    return image


def make_synthetic_imagefolder(
    root: str | Path,
    classes: Sequence[str] = ("cat", "dog"),
    per_class: int = 12,
    size: int = 64,
    splits: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, Any]:
    """Write a small ImageFolder dataset with train/val/test splits.

    The layout is::

        root/train/cat/cat_0000.png
        root/val/cat/...
        root/test/cat/...

    Args:
        root: Destination folder.
        classes: Class folder names.
        per_class: Number of images per class in total.
        size: Image side length in pixels.
        splits: Train, validation and test fractions (must sum to 1).
        seed: Random seed for sampling.

    Returns:
        Dictionary with ``root``, ``classes`` and ``counts`` (split -> class ->
        number of images).
    """
    if per_class < 3:
        raise ValueError("per_class must be at least 3")
    if abs(sum(splits) - 1.0) > 1e-6:
        raise ValueError("splits must sum to 1.0")
    if not classes:
        raise ValueError("classes must not be empty")

    destination = Path(root)
    if destination.exists():
        shutil.rmtree(destination)

    rng = random.Random(seed)
    counts: dict[str, dict[str, int]] = {name: {} for name in ("train", "val", "test")}
    for class_index, class_name in enumerate(classes):
        indices = list(range(per_class))
        rng.shuffle(indices)
        n_train = max(1, int(per_class * splits[0]))
        n_val = max(1, int(per_class * splits[1]))
        n_val = min(n_val, per_class - n_train - 1)
        n_test = per_class - n_train - n_val
        assignment = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        for position, split in enumerate(assignment):
            folder = destination / split / class_name
            folder.mkdir(parents=True, exist_ok=True)
            image = make_synthetic_image(
                size=size, class_index=class_index, seed=seed + indices[position]
            )
            image.save(folder / f"{class_name}_{position:04d}.png")
            counts[split][class_name] = counts[split].get(class_name, 0) + 1

    return {
        "root": str(destination),
        "classes": list(classes),
        "counts": counts,
    }


def prepare_cifar10(
    root: str | Path = "data",
    train: bool = True,
    download: bool = True,
    image_size: int | None = None,
    classes: Sequence[int] | None = None,
    per_class: int | None = None,
    seed: int = 42,
) -> Any:
    """Load CIFAR-10, optionally resized and reduced to a balanced subset.

    Args:
        root: Download folder.
        train: Use the training split when true, otherwise the test split.
        download: Download when the files are missing.
        image_size: Optional resize target (for example ``32`` or ``64``).
        classes: Optional list of class ids to keep.
        per_class: Optional maximum number of images per kept class.
        seed: Sampling seed.

    Returns:
        A torchvision dataset or a ``torch.utils.data.Subset`` of it.
    """
    from torchvision import datasets, transforms

    class FastCIFAR10(datasets.CIFAR10):
        """CIFAR-10 with a faster mirror; the file and MD5 are identical."""

        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz"

    transform_list = []
    if image_size:
        transform_list.append(transforms.Resize((image_size, image_size)))
    transform_list.append(transforms.ToTensor())
    transform = transforms.Compose(transform_list)

    dataset = FastCIFAR10(root=str(root), train=train, download=download, transform=transform)
    targets = list(dataset.targets)
    if classes is not None:
        keep = {int(c) for c in classes}
        indices = [i for i, target in enumerate(targets) if target in keep]
        if per_class is not None:
            rng = random.Random(seed)
            by_class: dict[int, list[int]] = defaultdict(list)
            for index in indices:
                by_class[targets[index]].append(index)
            sampled: list[int] = []
            for class_id in sorted(by_class):
                items = by_class[class_id]
                rng.shuffle(items)
                sampled.extend(items[:per_class])
            indices = sorted(sampled)
        import torch

        return torch.utils.data.Subset(dataset, indices)
    return dataset


def prepare_pets_mini(
    dest: str | Path = "data/pets_mini",
    download_root: str | Path = "data",
    per_class: int = 200,
    classes: Sequence[str] = ("cat", "dog"),
    breeds: bool = False,
    download: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a small ImageFolder copy of Oxford-IIIT Pet (cat versus dog).

    Args:
        dest: Destination ImageFolder root (train/val/test class folders).
        download_root: Where torchvision stores the original download.
        per_class: Maximum images per class.
        classes: ``("cat", "dog")`` or a list of breed names for a multi-class
            task. Breed names must match torchvision's folder names, e.g.
            ``"Beagle"`` or ``"Persian"``.
        breeds: Kept for readability; when true the ``classes`` are breeds.
        download: Download the dataset when missing.
        seed: Shuffle seed before selecting images.

    Returns:
        Dictionary with ``root``, ``counts`` and ``classes``.
    """
    from torchvision.datasets import OxfordIIITPet

    del breeds  # the behaviour is driven by ``classes``
    destination = Path(dest)
    dataset = OxfordIIITPet(
        root=str(download_root), split="trainval", target_types="category", download=download
    )
    base = Path(getattr(dataset, "_base_folder", Path(dataset.root) / "oxford-iiit-pet"))
    annotation_file = base / "annotations" / "list.txt"
    if not annotation_file.exists():
        raise FileNotFoundError(
            f"Oxford-IIIT Pet annotations not found at {annotation_file}. "
            "Run once with download=True and an internet connection."
        )

    species_by_stem: dict[str, int] = {}
    breed_by_stem: dict[str, str] = {}
    with annotation_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            stem, species = parts[0], int(parts[2])
            species_by_stem[stem] = species
            breed_by_stem[stem] = stem.rsplit("_", 1)[0]

    images: list[tuple[Path, str]] = []
    for image_path in getattr(dataset, "_images", []):
        path = Path(image_path)
        stem = path.stem
        species = species_by_stem.get(stem)
        if species is None:
            continue
        breed = breed_by_stem.get(stem, "")
        label = PET_SPECIES.get(species, breed)
        if label in classes:
            images.append((path, label))

    rng = random.Random(seed)
    by_class: dict[str, list[Path]] = defaultdict(list)
    for path, label in images:
        by_class[label].append(path)
    for label in by_class:
        rng.shuffle(by_class[label])
        by_class[label] = by_class[label][:per_class]

    if destination.exists():
        shutil.rmtree(destination)
    counts: dict[str, dict[str, int]] = {name: {} for name in ("train", "val", "test")}
    for label, paths in sorted(by_class.items()):
        n_total = len(paths)
        n_train = max(1, int(n_total * 0.7))
        n_val = max(1, int(n_total * 0.15))
        n_val = min(n_val, n_total - n_train - 1) if n_total - n_train > 1 else 0
        for index, path in enumerate(paths):
            split = "train" if index < n_train else ("val" if index < n_train + n_val else "test")
            folder = destination / split / label
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, folder / path.name)
            counts[split][label] = counts[split].get(label, 0) + 1

    return {"root": str(destination), "counts": counts, "classes": list(by_class)}


def imagefolder_counts(root: str | Path) -> dict[str, int]:
    """Count images per class in an ImageFolder-style folder."""
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    folder = Path(root)
    counts: dict[str, int] = {}
    if not folder.exists():
        return counts
    for class_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        counts[class_dir.name] = sum(
            1 for item in class_dir.rglob("*") if item.suffix.lower() in allowed
        )
    return counts
