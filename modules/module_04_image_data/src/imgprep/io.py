"""Small image input/output helpers used by every stage.

PIL reads an image as ``(H, W, 3)`` ``uint8`` in RGB order. Everything in this
module returns RGB, never BGR, so a model cannot learn the wrong colour order
by accident.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})


def iter_images(root: str | Path) -> Iterator[Path]:
    """Yield image files below a folder in deterministic order.

    Args:
        root: Folder to search recursively.

    Yields:
        Paths whose suffix is a known image extension.
    """
    folder = Path(root)
    if not folder.exists():
        return
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def is_image(path: str | Path) -> bool:
    """Return True when the path has an image suffix.

    Args:
        path: File path.

    Returns:
        True for supported extensions.
    """
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image and convert it to RGB.

    Args:
        path: Image file.

    Returns:
        A loaded RGB ``PIL.Image.Image`` (caller owns it).

    Raises:
        FileNotFoundError: If the file does not exist.
        PIL.UnidentifiedImageError: If the bytes are not an image.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Image not found: {source}")
    with Image.open(source) as image:
        return image.convert("RGB")


def load_array(path: str | Path) -> Any:
    """Load an image as a NumPy array in ``(H, W, 3)`` uint8 RGB order.

    Args:
        path: Image file.

    Returns:
        A NumPy array with shape ``(height, width, 3)`` and dtype ``uint8``.
    """
    import numpy as np

    return np.asarray(load_rgb(path), dtype=np.uint8)


def load_grayscale(path: str | Path) -> Any:
    """Load an image as a two-dimensional uint8 array.

    Args:
        path: Image file.

    Returns:
        Array with shape ``(height, width)``.
    """
    import numpy as np

    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        Lower-case hexadecimal digest.
    """
    from labkit import sha256_file

    return sha256_file(path)


def write_csv(
    path: str | Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> Path:
    """Write dictionaries to a UTF-8 CSV file.

    Args:
        path: Destination file; parent folders are created.
        rows: Iterable of dictionaries.
        fieldnames: Column order; inferred from the first row when omitted.

    Returns:
        The written path.
    """
    import csv

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    materialised = list(rows)
    if fieldnames is None:
        fieldnames = list(materialised[0].keys()) if materialised else []
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(materialised)
    logger.info("Wrote %d rows to %s", len(materialised), destination)
    return destination


def save_image(image: Image.Image, path: str | Path) -> Path:
    """Save a PIL image, creating parent folders.

    Args:
        image: Image to save.
        path: Destination path.

    Returns:
        The written path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    return destination


__all__ = [
    "IMAGE_SUFFIXES",
    "is_image",
    "iter_images",
    "load_array",
    "load_grayscale",
    "load_rgb",
    "save_image",
    "sha256",
    "write_csv",
]
