"""Cheap quality scores that point a human at suspicious images.

Scores (all computed with NumPy, no OpenCV):

* **brightness** - mean grayscale value, 0 (black) to 255 (white);
* **sharpness** - variance of the 4-neighbour Laplacian; blurry images have a
  low value because neighbouring pixels change slowly;
* **size and aspect ratio** - very small or extremely stretched images carry
  little usable signal.

The computer flags; a person decides. Never delete a flagged image
automatically: a blurry photo may be exactly what the deployed system receives.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)

QUALITY_COLUMNS = [
    "file",
    "label",
    "width",
    "height",
    "aspect_ratio",
    "brightness",
    "sharpness",
    "flags",
    "ok",
]


@dataclass(frozen=True)
class QualityThresholds:
    """Thresholds for the automatic quality flags.

    Attributes:
        min_side: Smallest acceptable width and height in pixels.
        min_brightness: Below this mean grayscale value the image is dark.
        max_brightness: Above this mean grayscale value the image is bright.
        min_sharpness: Below this Laplacian variance the image is blurry.
        max_aspect_ratio: Above this width/height ratio the image is stretched.
    """

    min_side: int = 64
    min_brightness: float = 40.0
    max_brightness: float = 215.0
    min_sharpness: float = 50.0
    max_aspect_ratio: float = 3.0

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> QualityThresholds:
        """Build thresholds from a YAML ``quality`` mapping.

        Args:
            config: Mapping with optional keys matching the field names.

        Returns:
            A validated :class:`QualityThresholds`.
        """
        data = dict(config or {})
        thresholds = cls(
            min_side=int(data.get("min_side", cls.min_side)),
            min_brightness=float(data.get("min_brightness", cls.min_brightness)),
            max_brightness=float(data.get("max_brightness", cls.max_brightness)),
            min_sharpness=float(data.get("min_sharpness", cls.min_sharpness)),
            max_aspect_ratio=float(data.get("max_aspect_ratio", cls.max_aspect_ratio)),
        )
        if thresholds.min_side <= 0:
            raise ValueError("min_side must be positive")
        if thresholds.min_brightness >= thresholds.max_brightness:
            raise ValueError("min_brightness must be below max_brightness")
        return thresholds


def laplacian_variance(gray: np.ndarray) -> float:
    """Return the variance of the 4-neighbour Laplacian.

    Args:
        gray: Two-dimensional array of brightness values.

    Returns:
        Variance of the Laplacian response. Low for blurry or flat images.
    """
    values = np.asarray(gray, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("laplacian_variance expects a 2-D grayscale array")
    if min(values.shape) < 3:
        return 0.0
    centre = values[1:-1, 1:-1]
    laplacian = (
        -4.0 * centre + values[:-2, 1:-1] + values[2:, 1:-1] + values[1:-1, :-2] + values[1:-1, 2:]
    )
    return float(laplacian.var())


def analyse_image(
    path: str | Path,
    thresholds: QualityThresholds | None = None,
    *,
    root: str | Path | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Compute brightness, sharpness, size and flags for one image.

    Args:
        path: Image file.
        thresholds: Flag thresholds; defaults are used when omitted.
        root: Optional dataset root used to store a relative ``file`` value.
        label: Optional class label stored in the row.

    Returns:
        A row with ``file``, ``label``, ``width``, ``height``, ``aspect_ratio``,
        ``brightness``, ``sharpness``, ``flags`` and ``ok``.

    Raises:
        FileNotFoundError: If the image does not exist.
    """
    limits = thresholds or QualityThresholds()
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Image not found: {source}")
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        gray = np.asarray(rgb.convert("L"), dtype=np.float64)
    brightness = float(gray.mean())
    sharpness = laplacian_variance(gray)
    aspect = width / height if height else 0.0

    flags: list[str] = []
    if brightness < limits.min_brightness:
        flags.append("too_dark")
    if brightness > limits.max_brightness:
        flags.append("too_bright")
    if sharpness < limits.min_sharpness:
        flags.append("blurry")
    if min(width, height) < limits.min_side:
        flags.append("tiny")
    if aspect > limits.max_aspect_ratio or (aspect and 1 / aspect > limits.max_aspect_ratio):
        flags.append("extreme_aspect")

    if root is not None:
        try:
            relative = source.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            relative = source.as_posix()
    else:
        relative = source.as_posix()
    return {
        "file": relative,
        "label": label or source.parent.name,
        "width": width,
        "height": height,
        "aspect_ratio": round(aspect, 3),
        "brightness": round(brightness, 2),
        "sharpness": round(sharpness, 2),
        "flags": "; ".join(flags),
        "ok": not flags,
    }


def quality_table(
    paths: list[str | Path],
    thresholds: QualityThresholds | None = None,
    *,
    root: str | Path | None = None,
) -> pd.DataFrame:
    """Build a quality table for many images.

    Args:
        paths: Image files.
        thresholds: Flag thresholds.
        root: Optional dataset root for relative file names.

    Returns:
        DataFrame with :data:`QUALITY_COLUMNS`. Images that cannot be read are
        included with the flag ``unreadable``.
    """
    limits = thresholds or QualityThresholds()
    rows: list[dict[str, Any]] = []
    for raw_path in sorted(Path(item) for item in paths):
        try:
            rows.append(analyse_image(raw_path, limits, root=root))
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the scan
            logger.warning("Could not measure %s: %s", raw_path, exc)
            if root is not None:
                try:
                    relative = raw_path.resolve().relative_to(Path(root).resolve()).as_posix()
                except ValueError:
                    relative = str(raw_path)
            else:
                relative = str(raw_path)
            rows.append(
                {
                    "file": relative,
                    "label": raw_path.parent.name,
                    "width": 0,
                    "height": 0,
                    "aspect_ratio": 0.0,
                    "brightness": 0.0,
                    "sharpness": 0.0,
                    "flags": "unreadable",
                    "ok": False,
                }
            )
    frame = pd.DataFrame(rows, columns=QUALITY_COLUMNS)
    logger.info(
        "Measured %d images; %d flagged for review",
        len(frame),
        int((~frame["ok"]).sum()) if not frame.empty else 0,
    )
    return frame


def save_quality_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write ``quality.csv`` and return its path.

    Args:
        frame: Output of :func:`quality_table`.
        path: Destination CSV.

    Returns:
        The written path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    logger.info("Wrote quality table to %s", destination)
    return destination


def flag_counts(frame: pd.DataFrame) -> dict[str, int]:
    """Count how often each flag fires.

    Args:
        frame: Output of :func:`quality_table`.

    Returns:
        Mapping of flag name to count. ``ok`` images are not counted.
    """
    counts: dict[str, int] = {}
    for value in frame["flags"].fillna(""):
        for flag in str(value).split(";"):
            name = flag.strip()
            if name:
                counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def suspicious_images(frame: pd.DataFrame, limit: int = 24) -> pd.DataFrame:
    """Return the most suspicious rows, flagged first and blurriest first.

    Args:
        frame: Output of :func:`quality_table`.
        limit: Maximum number of rows.

    Returns:
        A sorted subset of the frame.
    """
    if frame.empty:
        return frame
    ordered = frame.sort_values(
        by=["ok", "sharpness", "brightness"],
        ascending=[True, True, True],
    )
    return ordered.head(limit)


def contact_sheet(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    root: str | Path,
    limit: int = 24,
    columns: int = 6,
) -> Path:
    """Draw a contact sheet of the most suspicious images.

    Args:
        frame: Output of :func:`quality_table`.
        path: Destination PNG.
        root: Dataset root that ``frame['file']`` is relative to.
        limit: Maximum images to show.
        columns: Grid columns.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import save_figure, set_style

    set_style()
    selected = suspicious_images(frame, limit=limit)
    if selected.empty:
        raise ValueError("No images to place on the contact sheet")
    rows = int(np.ceil(len(selected) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(columns * 2.3, rows * 2.6))
    axes_array = np.atleast_1d(axes).flatten()
    dataset_root = Path(root)
    for axis in axes_array:
        axis.axis("off")
    for axis, row in zip(axes_array, selected.to_dict("records"), strict=False):
        image_path = dataset_root / str(row["file"])
        try:
            with Image.open(image_path) as image:
                axis.imshow(image.convert("RGB"))
        except OSError:
            axis.text(0.5, 0.5, "unreadable", ha="center", va="center")
        flags = row["flags"] or "clean"
        axis.set_title(
            f"{Path(str(row['file'])).name}\n{row['brightness']:.0f} / {row['sharpness']:.0f}\n{flags}",
            fontsize=7.5,
        )
    figure.suptitle(
        "Most suspicious images: brightness / sharpness and flags",
        fontsize=13,
        fontweight="bold",
    )
    destination = save_figure(figure, path)
    logger.info("Saved contact sheet to %s", destination)
    return destination


def quality_histograms(frame: pd.DataFrame, path: str | Path) -> Path:
    """Draw brightness and sharpness distributions with threshold lines.

    Args:
        frame: Output of :func:`quality_table`.
        path: Destination PNG.

    Returns:
        The written path.
    """
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    set_style()
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].hist(frame["brightness"], bins=24, color=PALETTE[0])
    axes[0].set_title("Brightness (mean grayscale)")
    axes[0].set_xlabel("0 = black, 255 = white")
    axes[1].hist(frame["sharpness"], bins=24, color=PALETTE[1])
    axes[1].set_title("Sharpness (Laplacian variance)")
    axes[1].set_xlabel("low = blurry")
    figure.suptitle("Quality distributions: choose thresholds from the tails", fontsize=13)
    destination = save_figure(figure, path)
    logger.info("Saved quality histograms to %s", destination)
    return destination


__all__ = [
    "QUALITY_COLUMNS",
    "QualityThresholds",
    "analyse_image",
    "contact_sheet",
    "flag_counts",
    "laplacian_variance",
    "quality_histograms",
    "quality_table",
    "save_quality_csv",
    "suspicious_images",
]
