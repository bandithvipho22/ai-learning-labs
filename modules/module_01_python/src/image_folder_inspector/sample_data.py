"""Generate a small, deterministic image folder so the labs need no downloads."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from labkit import make_synthetic_imagefolder
from labkit.data import make_synthetic_image

logger = logging.getLogger(__name__)

DEFAULT_CLASSES: tuple[str, ...] = ("cat", "dog", "bird")


def generate_sample(
    root: str | Path = "data/sample",
    classes: Sequence[str] = DEFAULT_CLASSES,
    per_class: int = 8,
    size: int = 96,
    seed: int = 7,
    inject_problems: bool = True,
) -> dict[str, Any]:
    """Write a tiny ImageFolder dataset with a few deliberate problems.

    The generator calls :func:`labkit.make_synthetic_imagefolder`, which writes
    ``root/train|val|test/<class>/*.png``. When ``inject_problems`` is true it
    also adds one zero-byte file, one truncated PNG and one tiny image so the
    inspector and its summary have something real to report.

    Args:
        root: Destination folder. An existing folder is replaced.
        classes: Class folder names.
        per_class: Total images per class (split into train, val and test).
        size: Square image side length in pixels.
        seed: Random seed for reproducible images.
        inject_problems: Add broken and tiny files when true.

    Returns:
        Dictionary with ``root``, ``classes``, ``counts`` and the list of
        injected ``problem_files``.
    """
    destination = Path(root)
    info = make_synthetic_imagefolder(
        root=destination,
        classes=classes,
        per_class=per_class,
        size=size,
        splits=(0.6, 0.2, 0.2),
        seed=seed,
    )

    problem_files: list[str] = []
    if inject_problems:
        first_class = destination / "train" / classes[0]
        zero_file = first_class / "zero_bytes.png"
        zero_file.write_bytes(b"")
        problem_files.append(zero_file.relative_to(destination).as_posix())

        truncated = first_class / "truncated.png"
        truncated.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        problem_files.append(truncated.relative_to(destination).as_posix())

        if len(classes) > 1:
            tiny = destination / "train" / classes[1] / "tiny_8px.png"
            make_synthetic_image(size=8, class_index=1, seed=seed).save(tiny)
            problem_files.append(tiny.relative_to(destination).as_posix())

    info["problem_files"] = problem_files
    logger.info("Generated sample data in %s", destination)
    return info
