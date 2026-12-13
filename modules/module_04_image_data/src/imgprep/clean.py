"""Find corrupt, duplicate, near-duplicate and tiny images.

Cleaning is an audit, not a delete spree. The raw files are opened read-only and
copied when they pass; every decision lands in ``cleaning_log.csv`` with a
reason. A person can review the log later.

Near-duplicates use a difference hash (dHash): resize the image to 9x8
grayscale, compare each pixel with its right neighbour, and store one bit per
comparison. Two images with a small Hamming distance look almost the same even
when their bytes differ.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image, ImageEnhance

from imgprep.io import iter_images, sha256, write_csv

logger = logging.getLogger(__name__)

LOG_COLUMNS = ["file", "label", "action", "reason", "detail"]


@dataclass
class CleanReport:
    """Result of one cleaning pass.

    Attributes:
        raw_root: Folder that was inspected (never modified).
        clean_root: Folder that received the kept copies.
        total: Images inspected.
        kept: Images copied to the clean folder.
        removed: Images excluded, with a logged reason.
        reasons: Counts per removal reason.
        log_path: Path of ``cleaning_log.csv``.
        labels_path: Path of ``labels_clean.csv``.
        log: One row per inspected file.
        kept_frame: Metadata for the kept images.
    """

    raw_root: Path
    clean_root: Path
    total: int
    kept: int
    removed: int
    reasons: dict[str, int]
    log_path: Path
    labels_path: Path
    log: list[dict[str, Any]] = field(default_factory=list)
    kept_frame: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-friendly summary."""
        return {
            "raw_root": str(self.raw_root),
            "clean_root": str(self.clean_root),
            "total": self.total,
            "kept": self.kept,
            "removed": self.removed,
            "reasons": dict(sorted(self.reasons.items())),
            "log_path": str(self.log_path),
            "labels_path": str(self.labels_path),
        }


def verify_image(path: str | Path) -> tuple[bool, str | None]:
    """Check that PIL can open, verify and decode an image.

    ``Image.verify()`` catches truncated files; a second open with ``load()``
    catches files that verify accepts but cannot decode.

    Args:
        path: Image file.

    Returns:
        Tuple ``(ok, error_message)``. The message is ``None`` when ok.
    """
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
    except Exception as exc:  # noqa: BLE001 - PIL raises many exception types
        return False, f"{type(exc).__name__}: {exc}"
    return True, None


def dhash(image: Image.Image | str | Path, hash_size: int = 8) -> int:
    """Compute a difference hash for an image.

    Args:
        image: PIL image or path to one.
        hash_size: Number of bits per side; 8 gives a 64-bit hash.

    Returns:
        Integer hash. Identical images give identical values; a small Hamming
        distance means the images look almost the same.

    Raises:
        FileNotFoundError: If a path is given and does not exist.
    """
    import numpy as np

    if isinstance(image, Image.Image):
        source = image
    else:
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        source = Image.open(path)
    try:
        gray = source.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    finally:
        if not isinstance(image, Image.Image):
            source.close()
    differences = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in differences.flatten():
        value = (value << 1) | int(bit)
    return value


def dhash_distance(first: int, second: int) -> int:
    """Return the Hamming distance between two integer hashes.

    Args:
        first: First dHash.
        second: Second dHash.

    Returns:
        Number of differing bits.
    """
    return int((first ^ second).bit_count())


def find_near_duplicates(
    paths: list[str | Path],
    threshold: int = 6,
    hash_size: int = 8,
) -> dict[Path, tuple[Path, int]]:
    """Group near-duplicate images by dHash distance.

    Args:
        paths: Image files to compare.
        threshold: Maximum Hamming distance still considered a near-duplicate.
        hash_size: dHash size in bits per side.

    Returns:
        Mapping ``duplicate -> (original, distance)`` for every match. The first
        file in sorted order is treated as the original.
    """
    accepted: list[tuple[Path, int]] = []
    duplicates: dict[Path, tuple[Path, int]] = {}
    for raw_path in sorted(Path(item) for item in paths):
        try:
            digest = dhash(raw_path, hash_size=hash_size)
        except (OSError, ValueError) as exc:
            logger.warning("Could not hash %s: %s", raw_path, exc)
            continue
        match: tuple[Path, int] | None = None
        for original_path, original_hash in accepted:
            distance = dhash_distance(digest, original_hash)
            if distance <= threshold:
                match = (original_path, distance)
                break
        if match is None:
            accepted.append((raw_path, digest))
        else:
            duplicates[raw_path] = match
    return duplicates


def clean_dataset(
    raw_root: str | Path,
    dest: str | Path,
    *,
    labels: pd.DataFrame | None = None,
    min_side: int = 64,
    near_threshold: int = 6,
) -> CleanReport:
    """Inspect ``raw_root`` and copy acceptable images to ``dest/clean``.

    Checks run in this order: decode, size, exact SHA-256 duplicate, then
    near-duplicate by dHash. The first acceptable copy is kept.

    Args:
        raw_root: Folder with one subfolder per class. Never modified.
        dest: Dataset workspace; output goes to ``dest/clean`` and
            ``dest/cleaning_log.csv``.
        labels: Optional build metadata with ``file``, ``label`` and tracking
            columns. Missing rows get neutral values.
        min_side: Minimum width and height in pixels.
        near_threshold: dHash Hamming distance treated as a near-duplicate.

    Returns:
        A :class:`CleanReport`.
    """
    source = Path(raw_root)
    destination = Path(dest)
    if not source.exists():
        raise FileNotFoundError(f"Raw image folder not found: {source}")
    if labels is None:
        candidate = destination / "labels.csv"
        if candidate.exists():
            labels = pd.read_csv(candidate, dtype=str)
            logger.info("Using build metadata from %s", candidate)
    clean_root = destination / "clean"
    if clean_root.exists():
        import shutil

        shutil.rmtree(clean_root)
    clean_root.mkdir(parents=True, exist_ok=True)
    (destination / "labels_clean.csv").unlink(missing_ok=True)

    metadata: dict[tuple[str, str], dict[str, Any]] = {}
    if labels is not None and not labels.empty:
        for row in labels.to_dict("records"):
            key = (str(row.get("label", "")), Path(str(row.get("file", ""))).name)
            metadata[key] = row

    seen_exact: dict[str, Path] = {}
    accepted_hashes: list[tuple[Path, int]] = []
    log: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    reasons: dict[str, int] = {}
    total = 0
    kept = 0

    for path in iter_images(source):
        total += 1
        class_name = path.parent.name
        relative = (
            path.relative_to(destination).as_posix() if destination in path.parents else path.name
        )
        ok, error = verify_image(path)
        reason = ""
        detail = ""
        dimensions: tuple[int, int] | None = None
        digest = ""
        if not ok:
            reason = "corrupt"
            detail = error or "cannot decode"
        else:
            with Image.open(path) as image:
                dimensions = image.size
            if min(dimensions) < min_side:
                reason = "too_small"
                detail = f"{dimensions[0]}x{dimensions[1]} < {min_side}px"
            else:
                digest = sha256(path)
                if digest in seen_exact:
                    reason = "exact_duplicate"
                    detail = f"same bytes as {seen_exact[digest].name}"
                else:
                    hash_value = dhash(path)
                    match: tuple[Path, int] | None = None
                    for original_path, original_hash in accepted_hashes:
                        distance = dhash_distance(hash_value, original_hash)
                        if distance <= near_threshold:
                            match = (original_path, distance)
                            break
                    if match is not None:
                        reason = "near_duplicate"
                        detail = f"dHash distance {match[1]} from {match[0].name}"
                    else:
                        seen_exact[digest] = path
                        accepted_hashes.append((path, hash_value))

        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
            log.append(
                {
                    "file": relative,
                    "label": class_name,
                    "action": "removed",
                    "reason": reason,
                    "detail": detail,
                }
            )
            continue

        target = clean_root / class_name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        kept += 1
        log.append(
            {
                "file": relative,
                "label": class_name,
                "action": "kept",
                "reason": "",
                "detail": "",
            }
        )
        row = dict(metadata.get((class_name, path.name), {}))
        rows.append(
            {
                "file": f"clean/{class_name}/{path.name}",
                "label": class_name,
                "source": row.get("source", "unknown"),
                "date": row.get("date", ""),
                "camera": row.get("camera", "unknown"),
                "annotator": row.get("annotator", "unknown"),
                "width": dimensions[0] if dimensions else 0,
                "height": dimensions[1] if dimensions else 0,
            }
        )

    log_path = write_csv(destination / "cleaning_log.csv", log, LOG_COLUMNS)
    kept_frame = pd.DataFrame(rows)
    labels_path = destination / "labels_clean.csv"
    if not kept_frame.empty:
        kept_frame.to_csv(labels_path, index=False)
    removed = total - kept
    logger.info(
        "Cleaned %d images: %d kept, %d removed (%s)",
        total,
        kept,
        removed,
        ", ".join(f"{key}={value}" for key, value in sorted(reasons.items())) or "none",
    )
    return CleanReport(
        raw_root=source,
        clean_root=clean_root,
        total=total,
        kept=kept,
        removed=removed,
        reasons=reasons,
        log_path=log_path,
        labels_path=labels_path,
        log=log,
        kept_frame=kept_frame,
    )


def inject_demo_problems(raw_root: str | Path) -> list[Path]:
    """Add deliberate faults to a raw pool for teaching and smoke tests.

    The additions are the four cleaning faults plus two quality faults:

    * exact byte duplicate,
    * near-duplicate (brightness-shifted copy),
    * corrupt text saved with a ``.png`` suffix,
    * 12x12 tiny image,
    * dark image,
    * blurry (flat) image.

    Args:
        raw_root: Raw pool with at least one class folder and one image.

    Returns:
        Paths of the added files.

    Raises:
        FileNotFoundError: If the pool has no images to copy.
    """
    import numpy as np

    root = Path(raw_root)
    images = list(iter_images(root))
    if not images:
        raise FileNotFoundError(f"No images in {root} to duplicate")
    first = images[0]
    class_dir = first.parent
    size = Image.open(first).size
    created: list[Path] = []

    exact = class_dir / "zz_demo_duplicate.png"
    exact.write_bytes(first.read_bytes())
    created.append(exact)

    near = class_dir / "zz_demo_near_duplicate.png"
    with Image.open(first) as image:
        ImageEnhance.Brightness(image.convert("RGB")).enhance(1.05).save(near)
    created.append(near)

    corrupt = class_dir / "zz_demo_corrupt.png"
    corrupt.write_bytes(b"this is not a PNG file, only text pretending to be one")
    created.append(corrupt)

    tiny = class_dir / "zz_demo_tiny.png"
    Image.new("RGB", (12, 12), (120, 120, 120)).save(tiny)
    created.append(tiny)

    dark = class_dir / "zz_demo_dark.png"
    rng = np.random.default_rng(3)
    dark_pixels = rng.integers(0, 18, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(dark_pixels, mode="RGB").save(dark)
    created.append(dark)

    blurry = class_dir / "zz_demo_blurry.png"
    gradient = np.tile(np.linspace(90, 92, size[0], dtype=np.uint8), (size[1], 1))
    Image.fromarray(np.stack([gradient] * 3, axis=-1), mode="RGB").save(blurry)
    created.append(blurry)

    logger.info("Injected %d demo problems into %s", len(created), class_dir)
    return created


__all__ = [
    "LOG_COLUMNS",
    "CleanReport",
    "clean_dataset",
    "dhash",
    "dhash_distance",
    "find_near_duplicates",
    "inject_demo_problems",
    "verify_image",
]
