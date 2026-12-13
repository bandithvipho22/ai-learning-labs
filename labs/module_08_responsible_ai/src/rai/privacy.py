"""Strip EXIF metadata (including GPS) and report what was removed.

Photos taken on a phone often carry the camera model, a timestamp and precise
GPS coordinates. Those fields are not needed to classify an image and can
expose a person's home or workplace. :func:`strip_exif` decodes the pixels and
re-encodes a new image without metadata, so there is no external tool to
install. Always keep the original in a controlled store; this helper writes a
new file.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
GPS_IFD = 0x8825


def _json_safe(value: Any) -> Any:
    """Convert Pillow EXIF values to JSON-friendly Python objects."""
    if isinstance(value, bytes):
        return value.hex()[:64]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def _gps_decimal(gps: dict[int, Any]) -> dict[str, float] | None:
    """Convert a GPS IFD to decimal latitude and longitude when possible."""
    try:
        latitude = float(gps[2])
        longitude = float(gps[4])
        if str(gps.get(1, "N")).upper() in {"S"}:
            latitude = -latitude
        if str(gps.get(3, "E")).upper() in {"W"}:
            longitude = -longitude
    except (KeyError, TypeError, ValueError):
        return None
    return {"latitude": round(latitude, 6), "longitude": round(longitude, 6)}


def metadata_report(path: str | Path) -> dict[str, Any]:
    """Read an image and describe the metadata it contains.

    Args:
        path: Image file.

    Returns:
        Dictionary with ``format``, ``size``, ``exif_tags``, ``gps``,
        ``has_gps`` and ``has_exif``. Values are JSON-friendly.
    """
    from PIL import ExifTags, Image

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"image not found: {source}")
    with Image.open(source) as image:
        exif = image.getexif()
        tags = {
            ExifTags.TAGS.get(tag_id, str(tag_id)): _json_safe(value)
            for tag_id, value in exif.items()
            if tag_id != GPS_IFD
        }
        gps_raw = exif.get_ifd(GPS_IFD) if exif else {}
        gps_tags = {
            ExifTags.GPSTAGS.get(tag_id, str(tag_id)): _json_safe(value)
            for tag_id, value in gps_raw.items()
        }
        return {
            "path": str(source),
            "format": image.format,
            "mode": image.mode,
            "size": [int(image.width), int(image.height)],
            "bytes": source.stat().st_size,
            "exif_tags": {key: value for key, value in tags.items() if key not in {"GPSInfo"}},
            "gps_tags": gps_tags,
            "gps": _gps_decimal(gps_raw),
            "has_gps": bool(gps_raw),
            "has_exif": bool(tags or gps_raw),
        }


def strip_exif(input_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Re-encode an image without EXIF, GPS or embedded metadata.

    The pixel orientation is applied first (``exif_transpose``), so the cleaned
    image looks the same in a viewer. The original file is never modified.

    Args:
        input_path: Source image.
        output_path: Destination image. The format follows the source format
            when Pillow can identify it, otherwise the destination suffix.

    Returns:
        Dictionary with ``before`` and ``after`` metadata reports plus
        ``removed_tags``, ``gps_before``, ``gps_after`` and ``verified``.

    Raises:
        ValueError: If the source cannot be decoded as an image.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    source = Path(input_path)
    destination = Path(output_path)
    if not source.exists():
        raise FileNotFoundError(f"image not found: {source}")
    if source.resolve() == destination.resolve():
        raise ValueError("refusing to overwrite the original image; choose a new path")

    before = metadata_report(source)
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
            image_format = opened.format or "PNG"
            mode = "RGB" if image.mode in {"P", "LA", "RGBA", "1"} else image.mode
            clean = Image.new(mode, image.size)
            clean.paste(image.convert(mode))
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"could not decode image {source}: {error}") from error

    destination.parent.mkdir(parents=True, exist_ok=True)
    save_options: dict[str, Any] = {}
    if image_format.upper() == "JPEG":
        save_options = {"quality": 95, "optimize": True}
    elif image_format.upper() == "PNG":
        save_options = {"optimize": True}
    clean.save(destination, format=image_format, **save_options)

    after = metadata_report(destination)
    before_keys = set(before["exif_tags"]) | set(before["gps_tags"])
    after_keys = set(after["exif_tags"]) | set(after["gps_tags"])
    verified = not after["has_exif"] and not after["has_gps"]
    logger.info(
        "Stripped %d metadata tags from %s (GPS before: %s)",
        len(before_keys - after_keys),
        source,
        bool(before["gps"]),
    )
    return {
        "source": str(source),
        "output": str(destination),
        "before": before,
        "after": after,
        "removed_tags": sorted(before_keys - after_keys),
        "gps_before": before["gps"],
        "gps_after": after["gps"],
        "verified": verified,
    }


def strip_directory(
    input_dir: str | Path,
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Strip metadata from every image below a folder.

    Non-image files are copied unchanged. Sub-folder structure is preserved.

    Args:
        input_dir: Source folder.
        output_dir: Destination folder; may equal no existing folder.

    Returns:
        One report per encountered image.
    """
    source_root = Path(input_dir)
    if not source_root.is_dir():
        raise FileNotFoundError(f"folder not found: {source_root}")
    destination_root = Path(output_dir)
    reports: list[dict[str, Any]] = []
    for path in sorted(source_root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source_root)
        target = destination_root / relative
        if path.suffix.lower() in IMAGE_SUFFIXES:
            reports.append(strip_exif(path, target))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return reports


def render_privacy_report(reports: list[dict[str, Any]]) -> str:
    """Render before/after metadata findings as Markdown."""
    lines = [
        "# Privacy report: EXIF and GPS removal",
        "",
        "| Image | Tags before | GPS before | Tags after | GPS after | Verified |",
        "|---|---:|---|---:|---|---|",
    ]
    for report in reports:
        before_count = len(report["before"]["exif_tags"]) + len(report["before"]["gps_tags"])
        after_count = len(report["after"]["exif_tags"]) + len(report["after"]["gps_tags"])
        gps_before = "yes" if report["before"]["has_gps"] else "no"
        gps_after = "yes" if report["after"]["has_gps"] else "no"
        verified = "yes" if report["verified"] else "NO"
        lines.append(
            f"| `{Path(report['source']).name}` | {before_count} | {gps_before} | "
            f"{after_count} | {gps_after} | {verified} |"
        )
    lines.extend(
        [
            "",
            "## What was removed",
            "",
        ]
    )
    for report in reports:
        if report["removed_tags"]:
            lines.append(f"- `{Path(report['source']).name}`: " + ", ".join(report["removed_tags"]))
        else:
            lines.append(f"- `{Path(report['source']).name}`: no metadata found")
    if any(report["gps_before"] for report in reports):
        lines.extend(["", "## GPS locations found before stripping", ""])
        for report in reports:
            if report["gps_before"]:
                lines.append(
                    f"- `{Path(report['source']).name}`: "
                    f"{report['gps_before']['latitude']}, "
                    f"{report['gps_before']['longitude']}"
                )
    lines.extend(
        [
            "",
            "The original files are unchanged. Keep them in an access-controlled "
            "store; publish or share only the cleaned copies.",
            "",
        ]
    )
    return "\n".join(lines)
