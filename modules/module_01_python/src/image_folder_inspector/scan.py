"""Read image metadata from a folder without ever modifying the files."""

from __future__ import annotations

import csv
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
"""File extensions the inspector treats as images."""

CSV_COLUMNS: tuple[str, ...] = (
    "file",
    "class",
    "format",
    "width",
    "height",
    "mode",
    "bytes",
    "problem",
)
"""Column order used by :func:`write_csv`."""


@dataclass(frozen=True)
class ImageRecord:
    """One row of the inspection CSV.

    Attributes:
        file: Path relative to the scanned root, using forward slashes.
        class_name: Name of the immediate parent folder (the ImageFolder label).
        format: Image format reported by Pillow, for example ``"PNG"``.
        width: Image width in pixels, or ``None`` when the file could not be read.
        height: Image height in pixels, or ``None`` when the file could not be read.
        mode: Pillow pixel mode such as ``"RGB"``, or an empty string on failure.
        bytes: File size on disk.
        problem: Empty when the image is usable, otherwise a short problem tag.
    """

    file: str
    class_name: str
    format: str
    width: int | None
    height: int | None
    mode: str
    bytes: int
    problem: str = ""

    def as_row(self) -> dict[str, str | int | None]:
        """Return the record as a CSV-ready dictionary.

        Returns:
            Mapping whose keys match :data:`CSV_COLUMNS`.
        """
        return {
            "file": self.file,
            "class": self.class_name,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "mode": self.mode,
            "bytes": self.bytes,
            "problem": self.problem,
        }


def class_name_for(path: Path, root: Path) -> str:
    """Return the ImageFolder class name for a file.

    The class is the immediate parent folder. Files directly inside ``root``
    are labelled ``"unlabelled"`` because they do not follow ImageFolder layout.

    Args:
        path: Image path.
        root: Folder that was scanned.

    Returns:
        Class label for the row.
    """
    if path.parent.resolve() == root.resolve():
        return "unlabelled"
    return path.parent.name


def find_images(
    root: str | Path,
    extensions: Sequence[str] = IMAGE_EXTENSIONS,
) -> list[Path]:
    """List image files below ``root`` in a stable order.

    Args:
        root: Folder to search recursively.
        extensions: Extensions to keep, compared case-insensitively.

    Returns:
        Sorted list of image paths.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
        NotADirectoryError: If ``root`` is a file.
    """
    folder = Path(root)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    allowed = {suffix.lower() for suffix in extensions}
    images = [
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed and not path.name.startswith(".")
    ]
    return sorted(images)


def scan_image(path: str | Path, root: str | Path, min_side: int = 16) -> ImageRecord:
    """Read one image and report metadata and problems.

    The function never raises for a broken image. It records ``"zero bytes"``,
    ``"unreadable"`` or ``"tiny"`` in the problem column instead, so one corrupt
    file cannot stop a large scan.

    Args:
        path: Image file to inspect.
        root: Folder used to compute the relative path and class label.
        min_side: Images with a shorter side than this are flagged as tiny.

    Returns:
        A populated :class:`ImageRecord`.
    """
    image_path = Path(path)
    root_path = Path(root)
    relative = image_path.relative_to(root_path).as_posix()
    size = image_path.stat().st_size if image_path.exists() else 0
    label = class_name_for(image_path, root_path)
    suffix = image_path.suffix.lstrip(".").upper() or "UNKNOWN"

    if size == 0:
        logger.warning("Zero-byte file: %s", image_path)
        return ImageRecord(relative, label, suffix, None, None, "", 0, "zero bytes")

    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            width, height = image.size
            mode = image.mode
            image_format = image.format or suffix
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        logger.warning("Cannot read %s: %s", image_path, exc)
        return ImageRecord(relative, label, suffix, None, None, "", size, "unreadable")

    problem = ""
    if width < min_side or height < min_side:
        problem = "tiny"

    return ImageRecord(
        file=relative,
        class_name=label,
        format=image_format,
        width=width,
        height=height,
        mode=mode,
        bytes=size,
        problem=problem,
    )


def scan_folder(
    root: str | Path,
    extensions: Sequence[str] = IMAGE_EXTENSIONS,
    min_side: int = 16,
) -> list[ImageRecord]:
    """Scan every image below a folder.

    Args:
        root: ImageFolder root to scan.
        extensions: Extensions to include.
        min_side: Shortest acceptable image side in pixels.

    Returns:
        One record per image, in path order.
    """
    folder = Path(root)
    images = find_images(folder, extensions)
    logger.info("Scanning %d images below %s", len(images), folder)
    return [scan_image(path, folder, min_side=min_side) for path in images]


def write_csv(records: Iterable[ImageRecord], out: str | Path) -> Path:
    """Write records to a UTF-8 CSV file.

    Args:
        records: Rows produced by :func:`scan_folder`.
        out: Destination CSV path; parent folders are created.

    Returns:
        The path that was written.
    """
    destination = Path(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for record in records:
            writer.writerow(record.as_row())
    logger.info("Wrote %s", destination)
    return destination
