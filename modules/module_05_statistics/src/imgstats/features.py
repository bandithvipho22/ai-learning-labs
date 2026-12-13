"""Per-image features used by every statistics lab.

One row per image with seven numbers: width, height, brightness, sharpness and
the three channel means. The sharpness score is the variance of a 3 by 3
Laplacian filter applied to the grayscale image. Blurry images have few edges,
so the filtered image has a small variance. The score needs no OpenCV.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "width",
    "height",
    "brightness",
    "sharpness",
    "mean_r",
    "mean_g",
    "mean_b",
]
META_COLUMNS = ["file", "split", "label"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB float array to luminance.

    Args:
        rgb: Array with shape ``(height, width, 3)``.

    Returns:
        Array with shape ``(height, width)``.
    """
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def laplacian_variance(grayscale: np.ndarray) -> float:
    """Return the variance of the 4-neighbour Laplacian response.

    Args:
        grayscale: Two-dimensional array of pixel values.

    Returns:
        Variance of the Laplacian inside the image border. A tiny or smooth
        image returns ``0.0``.
    """
    if grayscale.shape[0] < 3 or grayscale.shape[1] < 3:
        return 0.0
    response = (
        -4.0 * grayscale[1:-1, 1:-1]
        + grayscale[:-2, 1:-1]
        + grayscale[2:, 1:-1]
        + grayscale[1:-1, :-2]
        + grayscale[1:-1, 2:]
    )
    return float(response.var())


def image_features(path: str | Path) -> dict[str, float]:
    """Measure one image file.

    Args:
        path: Image path readable by Pillow.

    Returns:
        Dictionary with the seven :data:`FEATURE_COLUMNS`. Values are plain
        floats so the result can go straight into a DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        OSError: If Pillow cannot decode the image.
    """
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    with Image.open(image_path) as image:
        width, height = image.size
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    grayscale = _to_grayscale(rgb)
    return {
        "width": float(width),
        "height": float(height),
        "brightness": float(grayscale.mean()),
        "sharpness": laplacian_variance(grayscale),
        "mean_r": float(rgb[..., 0].mean()),
        "mean_g": float(rgb[..., 1].mean()),
        "mean_b": float(rgb[..., 2].mean()),
    }


def _image_files(folder: Path) -> list[Path]:
    """Return image files directly inside ``folder``, sorted by name."""
    if not folder.is_dir():
        return []
    return sorted(
        item
        for item in folder.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )


def discover_images(
    root: str | Path,
    splits: Sequence[str] = ("train", "val", "test"),
) -> list[tuple[Path, str, str]]:
    """List ``(path, split, label)`` triples in an ImageFolder tree.

    Two layouts are accepted:

    ``root/<split>/<class>/<image>``
        The layout written by :func:`labkit.make_synthetic_imagefolder`.
    ``root/<class>/<image>``
        A flat ImageFolder without splits; the split is reported as ``all``.

    Args:
        root: Dataset root.
        splits: Split folder names to look for.

    Returns:
        Sorted list of triples.

    Raises:
        FileNotFoundError: If ``root`` is not a directory.
    """
    dataset = Path(root)
    if not dataset.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {dataset}")

    records: list[tuple[Path, str, str]] = []
    split_names = set(splits)
    for entry in sorted(dataset.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name in split_names:
            for class_dir in sorted(item for item in entry.iterdir() if item.is_dir()):
                for image_path in _image_files(class_dir):
                    records.append((image_path, entry.name, class_dir.name))
        elif _image_files(entry):
            for image_path in _image_files(entry):
                records.append((image_path, "all", entry.name))
    return records


def _limit_records(
    records: list[tuple[Path, str, str]],
    limit: int | None,
    seed: int,
) -> list[tuple[Path, str, str]]:
    """Keep at most ``limit`` records, spread evenly over class groups."""
    if limit is None or limit >= len(records):
        return records

    rng = random.Random(seed)
    grouped: dict[tuple[str, str], list[tuple[Path, str, str]]] = {}
    for record in records:
        grouped.setdefault((record[1], record[2]), []).append(record)
    for key in grouped:
        rng.shuffle(grouped[key])

    selected: list[tuple[Path, str, str]] = []
    keys = sorted(grouped)
    position = 0
    while len(selected) < limit:
        added = False
        for key in keys:
            items = grouped[key]
            if position < len(items) and len(selected) < limit:
                selected.append(items[position])
                added = True
        if not added:
            break
        position += 1
    return sorted(selected, key=lambda item: (item[1], item[2], item[0].name))


def extract_features(
    root: str | Path,
    splits: Sequence[str] = ("train", "val", "test"),
    limit: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Build the ``features.csv`` table for an ImageFolder dataset.

    Args:
        root: Dataset root in one of the layouts accepted by
            :func:`discover_images`.
        splits: Split folder names to include.
        limit: Optional maximum number of images. The sample is spread evenly
            over split and class so rare groups are not dropped first.
        seed: Sampling seed used when ``limit`` is set.

    Returns:
        DataFrame with ``file``, ``split``, ``label`` and the seven feature
        columns, sorted by split, label and file name.

    Raises:
        ValueError: If no images were found.
    """
    dataset = Path(root)
    records = _limit_records(discover_images(dataset, splits), limit, seed)
    if not records:
        raise ValueError(f"no images found under {dataset}")

    rows: list[dict[str, object]] = []
    skipped = 0
    for image_path, split, label in records:
        try:
            features = image_features(image_path)
        except OSError as exc:
            skipped += 1
            logger.warning("Skipping unreadable image %s: %s", image_path, exc)
            continue
        row: dict[str, object] = {
            "file": image_path.relative_to(dataset).as_posix(),
            "split": split,
            "label": label,
        }
        row.update(features)
        rows.append(row)

    if not rows:
        raise ValueError(f"no readable images found under {dataset}")
    if skipped:
        logger.warning("Skipped %d unreadable image(s)", skipped)

    frame = pd.DataFrame(rows, columns=[*META_COLUMNS, *FEATURE_COLUMNS])
    return frame.sort_values(["split", "label", "file"]).reset_index(drop=True)


def save_features(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a feature table as UTF-8 CSV.

    Args:
        frame: Output of :func:`extract_features`.
        path: Destination CSV path.

    Returns:
        The written path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return destination


def load_features(path: str | Path) -> pd.DataFrame:
    """Read a feature table written by :func:`save_features`."""
    return pd.read_csv(path)


def mean_image_per_class(
    root: str | Path,
    split: str | None = "train",
    image_size: int = 64,
    classes: Iterable[str] | None = None,
    max_per_class: int = 60,
) -> dict[str, np.ndarray]:
    """Average the pixels of every image in each class.

    Images are resized to ``image_size`` square before averaging, so the result
    is comparable across cameras. Averaging smooths away individual objects and
    leaves the typical colour and lighting of a class.

    Args:
        root: Dataset root.
        split: Split to use, or ``None`` for every split.
        image_size: Side length of the square average.
        classes: Optional class names to keep.
        max_per_class: Safety cap per class; a fixed seed makes the choice
            repeatable.

    Returns:
        Mapping of class name to an RGB array in the range 0 to 1 with shape
        ``(image_size, image_size, 3)``.

    Raises:
        ValueError: If no matching images were found.
    """
    records = discover_images(root)
    if split is not None:
        records = [record for record in records if record[1] == split]
    keep = set(classes) if classes is not None else None
    if keep is not None:
        records = [record for record in records if record[2] in keep]

    grouped: dict[str, list[Path]] = {}
    for path, _split, label in records:
        grouped.setdefault(label, []).append(path)

    rng = random.Random(0)
    averages: dict[str, np.ndarray] = {}
    for label in sorted(grouped):
        paths = grouped[label]
        rng.shuffle(paths)
        accumulators = []
        for path in paths[:max_per_class]:
            try:
                with Image.open(path) as image:
                    resized = image.convert("RGB").resize(
                        (image_size, image_size), Image.Resampling.LANCZOS
                    )
                    accumulators.append(np.asarray(resized, dtype=np.float32) / 255.0)
            except OSError as exc:
                logger.warning("Skipping unreadable image %s: %s", path, exc)
        if accumulators:
            averages[label] = np.mean(np.stack(accumulators), axis=0)

    if not averages:
        raise ValueError(f"no images found for split={split!r} under {root}")
    return averages
