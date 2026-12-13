"""Inspect an ImageFolder-style folder and summarise what is inside it.

The package is intentionally small: :mod:`image_folder_inspector.scan` reads
image metadata, :mod:`image_folder_inspector.stats` turns the rows into a
summary, and :mod:`image_folder_inspector.cli` exposes both as commands.
"""

from image_folder_inspector.scan import IMAGE_EXTENSIONS, ImageRecord, scan_folder
from image_folder_inspector.stats import format_summary, summarise

__all__ = [
    "IMAGE_EXTENSIONS",
    "ImageRecord",
    "format_summary",
    "scan_folder",
    "summarise",
]

__version__ = "1.0.0"
