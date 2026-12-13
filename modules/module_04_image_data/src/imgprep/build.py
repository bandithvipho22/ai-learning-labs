"""Collect images into one flat pool plus a labels.csv.

Three sources are supported:

* ``synthetic`` - generated locally by ``labkit.make_synthetic_imagefolder``.
  Every test and smoke run uses this source, so no network is needed.
* ``pets`` - Oxford-IIIT Pet through torchvision. The binary cat/dog task uses
  ``labkit.prepare_pets_mini``; a breed task reads torchvision's folder names.
* a local folder in ImageFolder layout (``class_name/*.jpg``), optionally
  already split into ``train/val/test``.

The build stage never edits the source. It copies selected files into
``dest/raw/<class>/`` and writes ``dest/labels.csv`` with one row per image:
``file,label,source,date,camera,annotator``.
"""

from __future__ import annotations

import logging
import random
import shutil
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from labkit.data import make_synthetic_imagefolder, prepare_pets_mini

from imgprep.io import IMAGE_SUFFIXES, write_csv

logger = logging.getLogger(__name__)

BINARY_PET_CLASSES = ("cat", "dog")
BREED_CLASSES = ("Beagle", "Bombay", "Persian", "Havanese", "Siamese")
LABEL_COLUMNS = ["file", "label", "source", "date", "camera", "annotator"]


def _clear_generated(path: Path) -> None:
    """Remove a generated folder or file, never a source folder."""
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _unique_name(target: Path, name: str) -> str:
    """Return a file name that does not collide in ``target``."""
    candidate = name
    stem = Path(name).stem
    suffix = Path(name).suffix
    counter = 1
    while (target / candidate).exists():
        counter += 1
        candidate = f"{stem}_{counter}{suffix}"
    return candidate


def _copy_selection(
    by_class: dict[str, list[tuple[Path, str]]],
    dest: Path,
    *,
    source_name: str,
    per_class: int | None,
    seed: int,
    camera_cycle: tuple[str, ...] = ("cam_A", "cam_B"),
    annotator: str = "importer",
) -> dict[str, Any]:
    """Copy a balanced selection and write labels.csv.

    Args:
        by_class: Mapping of class name to ``(source_path, original_split)``.
        dest: Dataset workspace; images go to ``dest/raw``.
        source_name: Value stored in the ``source`` column.
        per_class: Maximum images per class; ``None`` keeps all.
        seed: Shuffle seed before selection.
        camera_cycle: Camera values assigned round-robin, useful as a group.
        annotator: Value stored in the ``annotator`` column.

    Returns:
        Dictionary with ``root``, ``labels_path``, ``classes``, ``counts`` and
        ``rows``.
    """
    rng = random.Random(seed)
    raw = dest / "raw"
    _clear_generated(raw)
    labels_path = dest / "labels.csv"
    _clear_generated(labels_path)

    today = date.today().isoformat()
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for class_name in sorted(by_class):
        entries = list(by_class[class_name])
        rng.shuffle(entries)
        if per_class is not None:
            entries = entries[:per_class]
        target = raw / class_name
        target.mkdir(parents=True, exist_ok=True)
        for index, (path, _original_split) in enumerate(entries):
            name = _unique_name(target, path.name)
            shutil.copy2(path, target / name)
            camera = camera_cycle[index % len(camera_cycle)]
            rows.append(
                {
                    "file": f"raw/{class_name}/{name}",
                    "label": class_name,
                    "source": source_name,
                    "date": today,
                    "camera": camera,
                    "annotator": annotator,
                }
            )
        counts[class_name] = len(entries)
        logger.info("Collected %d images for %s", len(entries), class_name)

    write_csv(labels_path, rows, LABEL_COLUMNS)
    return {
        "root": str(dest),
        "labels_path": str(labels_path),
        "classes": sorted(by_class),
        "counts": counts,
        "rows": rows,
    }


def _group_from_source(source: Path) -> dict[str, list[tuple[Path, str]]]:
    """Group an ImageFolder tree by class, accepting pre-split folders."""
    by_class: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    split_names = {"train", "val", "test"}
    children = [child for child in source.iterdir() if child.is_dir()]
    looks_split = bool(children) and all(child.name in split_names for child in children)
    if looks_split:
        for split_dir in sorted(children):
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                for image in sorted(class_dir.rglob("*")):
                    if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                        by_class[class_dir.name].append((image, split_dir.name))
    else:
        for class_dir in sorted(children):
            for image in sorted(class_dir.rglob("*")):
                if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                    by_class[class_dir.name].append((image, "unsplit"))
    return dict(by_class)


def build_from_folder(
    source: str | Path,
    dest: str | Path,
    *,
    per_class: int | None = None,
    classes: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Import a local ImageFolder dataset into the flat raw pool.

    Args:
        source: Folder with one subfolder per class, or pre-split
            ``train/val/test`` folders.
        dest: Dataset workspace.
        per_class: Optional cap per class.
        classes: Optional class whitelist.
        seed: Selection seed.

    Returns:
        Build summary from :func:`_copy_selection`.

    Raises:
        FileNotFoundError: If the source folder is missing.
        ValueError: If no class folders or images are found, or the source and
            destination are the same folder.
    """
    source_path = Path(source).resolve()
    destination = Path(dest).resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Source dataset not found: {source_path}")
    if source_path == destination or destination in source_path.parents:
        raise ValueError("Source and destination must be different folders")

    grouped = _group_from_source(source_path)
    if classes:
        grouped = {name: items for name, items in grouped.items() if name in set(classes)}
    grouped = {name: items for name, items in grouped.items() if items}
    if not grouped:
        raise ValueError(f"No images found under {source_path}")

    return _copy_selection(
        grouped,
        destination,
        source_name=str(source_path),
        per_class=per_class,
        seed=seed,
        camera_cycle=("cam_A", "cam_B", "cam_C"),
        annotator="importer",
    )


def build_synthetic(
    dest: str | Path,
    *,
    classes: tuple[str, ...] | list[str] = BINARY_PET_CLASSES,
    per_class: int = 40,
    size: int = 96,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a synthetic ImageFolder dataset and flatten it into ``raw/``.

    Args:
        dest: Dataset workspace.
        classes: Class folder names.
        per_class: Images per class.
        size: Square image side in pixels.
        seed: Generation seed.

    Returns:
        Build summary from :func:`_copy_selection`.
    """
    destination = Path(dest)
    generated = destination / "_generated"
    make_synthetic_imagefolder(
        generated,
        classes=list(classes),
        per_class=per_class,
        size=size,
        seed=seed,
    )
    grouped = _group_from_source(generated)
    summary = _copy_selection(
        grouped,
        destination,
        source_name="synthetic",
        per_class=per_class,
        seed=seed,
        camera_cycle=tuple(f"synthetic_cam_{letter}" for letter in "ABCDEFGH"),
        annotator="generator",
    )
    shutil.rmtree(generated, ignore_errors=True)
    return summary


def build_pets(
    dest: str | Path,
    *,
    download_root: str | Path = "data",
    per_class: int = 200,
    classes: tuple[str, ...] | list[str] = BINARY_PET_CLASSES,
    breeds: bool = False,
    download: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Build a mini Oxford-IIIT Pet pool with cat/dog or breed labels.

    Args:
        dest: Dataset workspace.
        download_root: Where torchvision stores the full dataset.
        per_class: Maximum images per class.
        classes: ``cat``/``dog`` or breed folder names.
        breeds: Label with breed names instead of species.
        download: Download the dataset when missing. Tests never set this.
        seed: Selection seed.

    Returns:
        Build summary from :func:`_copy_selection`.

    Raises:
        RuntimeError: If a breed build runs without the annotations file.
    """
    destination = Path(dest)
    selected = list(classes)
    binary = not breeds and set(selected) <= set(BINARY_PET_CLASSES)

    if binary:
        mini = destination / "_pets_source"
        prepare_pets_mini(
            dest=mini,
            download_root=download_root,
            per_class=per_class,
            classes=selected,
            download=download,
            seed=seed,
        )
        grouped = _group_from_source(mini)
        summary = _copy_selection(
            grouped,
            destination,
            source_name="oxford_iiit_pet",
            per_class=per_class,
            seed=seed,
            camera_cycle=("unknown_camera",),
            annotator="dataset",
        )
        shutil.rmtree(mini, ignore_errors=True)
        return summary

    # Breed build. ``prepare_pets_mini`` labels species, so read the folder
    # names from torchvision directly instead of guessing from the species id.
    from torchvision.datasets import OxfordIIITPet

    dataset = OxfordIIITPet(
        root=str(download_root),
        split="trainval",
        target_types="category",
        download=download,
    )
    grouped_entries: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    for image_path in getattr(dataset, "_images", []):
        path = Path(image_path)
        label = path.parent.name
        if label in set(selected):
            grouped_entries[label].append((path, "trainval"))
    if not grouped_entries:
        raise RuntimeError(
            "No breed images found. Check the class names against the Oxford-IIIT Pet "
            "folders, for example Beagle, Bombay, Persian, Havanese, Siamese."
        )
    return _copy_selection(
        dict(grouped_entries),
        destination,
        source_name="oxford_iiit_pet",
        per_class=per_class,
        seed=seed,
        camera_cycle=("unknown_camera",),
        annotator="dataset",
    )


def build_dataset(
    config: dict[str, Any],
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Run the build stage from a configuration mapping.

    Args:
        config: Mapping with ``source``, ``dest``, ``classes``, ``per_class``
            and ``seed``. ``source`` is ``synthetic``, ``pets`` or a folder.
        root: Module root used to resolve relative paths.

    Returns:
        Build summary plus the resolved ``dest``.
    """
    module_root = Path(root) if root is not None else Path.cwd()
    dest = Path(str(config.get("dest", "data/image_dataset")))
    if not dest.is_absolute():
        dest = module_root / dest
    source = str(config.get("source", "synthetic")).strip()
    classes = list(config.get("classes") or BINARY_PET_CLASSES)
    per_class = int(config.get("per_class", 200))
    seed = int(config.get("seed", 42))

    if source.lower() == "synthetic":
        return build_synthetic(
            dest,
            classes=classes,
            per_class=per_class,
            size=int(config.get("image_size", 96)),
            seed=seed,
        )
    if source.lower() == "pets":
        download_root = Path(str(config.get("download_root", "data")))
        if not download_root.is_absolute():
            download_root = module_root / download_root
        return build_pets(
            dest,
            download_root=download_root,
            per_class=per_class,
            classes=classes,
            breeds=bool(config.get("breeds", False))
            or any(name not in BINARY_PET_CLASSES for name in classes),
            download=bool(config.get("download", True)),
            seed=seed,
        )
    return build_from_folder(source, dest, per_class=per_class, classes=classes, seed=seed)


__all__ = [
    "BINARY_PET_CLASSES",
    "BREED_CLASSES",
    "LABEL_COLUMNS",
    "build_dataset",
    "build_from_folder",
    "build_pets",
    "build_synthetic",
]
