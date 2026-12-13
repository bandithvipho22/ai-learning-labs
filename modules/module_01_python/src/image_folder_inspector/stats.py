"""Turn image rows into the counts, size statistics and problem summary."""

from __future__ import annotations

import logging
import statistics
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from labkit import save_json

from image_folder_inspector.scan import ImageRecord

logger = logging.getLogger(__name__)


def _number_stats(values: Sequence[int]) -> dict[str, int | float | None]:
    """Return min, median, mean and max for a list of numbers.

    Args:
        values: Numeric values; may be empty.

    Returns:
        Dictionary with the four statistics, using ``None`` when empty.
    """
    if not values:
        return {"min": None, "median": None, "mean": None, "max": None}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.fmean(values), 2),
        "max": max(values),
    }


def summarise(records: Sequence[ImageRecord]) -> dict[str, Any]:
    """Summarise a scan: class counts, formats, dimensions and problems.

    Size statistics use readable images only. Counts use every row, so a
    corrupt file still appears in its class total.

    Args:
        records: Rows from :func:`image_folder_inspector.scan.scan_folder`.

    Returns:
        JSON-friendly dictionary with ``total_images``, ``ok_images``,
        ``problem_images``, ``classes``, ``formats``, ``problems`` and
        ``sizes``.
    """
    class_counts = Counter(record.class_name for record in records)
    formats = Counter((record.format or "unknown").lower() for record in records)
    problems = Counter(record.problem for record in records if record.problem)

    readable = [record for record in records if record.width and record.height]
    widths = [int(record.width) for record in readable if record.width is not None]
    heights = [int(record.height) for record in readable if record.height is not None]
    file_sizes = [record.bytes for record in records if record.bytes > 0]

    summary: dict[str, Any] = {
        "total_images": len(records),
        "ok_images": len(readable),
        "problem_images": sum(problems.values()),
        "classes": dict(sorted(class_counts.items())),
        "formats": dict(sorted(formats.items())),
        "problems": dict(sorted(problems.items())),
        "sizes": {
            "width": _number_stats(widths),
            "height": _number_stats(heights),
            "bytes": _number_stats(file_sizes),
            "total_bytes": sum(record.bytes for record in records),
        },
    }
    logger.info("Summarised %d images", len(records))
    return summary


def format_summary(summary: dict[str, Any]) -> str:
    """Render a summary dictionary as short human-readable text.

    Args:
        summary: Output of :func:`summarise`.

    Returns:
        Multi-line report text.
    """
    sizes = summary["sizes"]
    width = sizes["width"]
    height = sizes["height"]
    total_bytes = sizes["total_bytes"]
    lines = [
        "Image folder summary",
        f"  images        : {summary['total_images']} "
        f"({summary['ok_images']} readable, {summary['problem_images']} problems)",
        f"  classes       : {summary['classes']}",
        f"  formats       : {summary['formats']}",
        f"  problems      : {summary['problems'] or 'none'}",
        f"  width  (px)   : min {width['min']} / median {width['median']} / max {width['max']}",
        f"  height (px)   : min {height['min']} / median {height['median']} / max {height['max']}",
        f"  total size    : {total_bytes / (1024 * 1024):.2f} MB",
    ]
    return "\n".join(lines)


def save_summary(summary: dict[str, Any], out: str | Path) -> Path:
    """Write a summary dictionary as JSON.

    Args:
        summary: Output of :func:`summarise`.
        out: Destination JSON path.

    Returns:
        The written path.
    """
    destination = save_json(out, summary)
    logger.info("Wrote summary to %s", destination)
    return destination
