"""Detect data leakage and demonstrate why it inflates a score.

Leakage is information from outside the training set sneaking into training or
evaluation. The checks in this module cover the four routes used in the course:

* exact duplicates across splits (identical SHA-256 hashes),
* near duplicates across splits (perceptual difference hash),
* groups (people, sessions, products) appearing in more than one split,
* label names written into file names.

:func:`run_leakage_ab` trains the same simple classifier on a leaky split and
on a clean group-aware split so learners can see the inflated accuracy.
"""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DEFAULT_SPLITS = ("train", "val", "test")


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scan_split_files(
    root: str | Path,
    splits: Sequence[str] = DEFAULT_SPLITS,
) -> list[dict[str, str]]:
    """List image files under ``root/<split>/<class>/``.

    Args:
        root: Dataset root containing split folders.
        splits: Split folder names to scan.

    Returns:
        One dictionary per image with ``path``, ``relative_path``, ``split``
        and ``label`` keys.
    """
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset folder not found: {dataset_root}")
    records: list[dict[str, str]] = []
    for split in splits:
        split_dir = dataset_root / split
        if not split_dir.is_dir():
            logger.warning("split folder missing: %s", split_dir)
            continue
        for path in sorted(split_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            records.append(
                {
                    "path": str(path),
                    "relative_path": path.relative_to(dataset_root).as_posix(),
                    "split": split,
                    "label": path.parent.name,
                }
            )
    return records


def find_duplicate_hashes(
    records: Sequence[dict[str, str]],
    across_splits_only: bool = True,
) -> list[dict[str, Any]]:
    """Find files with identical content.

    Args:
        records: Output of :func:`scan_split_files`.
        across_splits_only: Report a duplicate only when it crosses a split.

    Returns:
        List of groups with ``sha256``, ``relative_paths`` and ``splits``.
    """
    by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        by_hash[file_sha256(record["path"])].append(record)

    duplicates: list[dict[str, Any]] = []
    for digest, group in by_hash.items():
        if len(group) < 2:
            continue
        splits = sorted({record["split"] for record in group})
        if across_splits_only and len(splits) < 2:
            continue
        duplicates.append(
            {
                "sha256": digest,
                "relative_paths": sorted(record["relative_path"] for record in group),
                "splits": splits,
            }
        )
    return sorted(duplicates, key=lambda item: item["relative_paths"][0])


def difference_hash(path: str | Path, hash_size: int = 8) -> int:
    """Return a 64-bit difference hash (dHash) for an image.

    The image is converted to grayscale and resized to ``(hash_size+1,
    hash_size)``. Each bit records whether a pixel is brighter than its right
    neighbour, which is robust to small brightness and compression changes.
    """
    from PIL import Image

    with Image.open(path) as image:
        grayscale = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(grayscale, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return value


def hamming_distance(left: int, right: int) -> int:
    """Return the number of differing bits between two integer hashes."""
    return int(left ^ right).bit_count()


def find_near_duplicates(
    records: Sequence[dict[str, str]],
    max_distance: int = 6,
    across_splits_only: bool = True,
    hash_size: int = 8,
) -> list[dict[str, Any]]:
    """Find perceptually similar images with pairwise dHash comparison.

    Args:
        records: Output of :func:`scan_split_files`.
        max_distance: Maximum Hamming distance still treated as a near match.
        across_splits_only: Report pairs that cross a split only.
        hash_size: Side length of the dHash grid.

    Returns:
        List of ``left``, ``right``, ``splits`` and ``distance`` dictionaries.
    """
    if max_distance < 0:
        raise ValueError("max_distance must be non-negative")
    hashes = [
        (record, difference_hash(record["path"], hash_size), file_sha256(record["path"]))
        for record in records
    ]
    pairs: list[dict[str, Any]] = []
    for index, (left, left_hash, left_digest) in enumerate(hashes):
        for right, right_hash, right_digest in hashes[index + 1 :]:
            if across_splits_only and left["split"] == right["split"]:
                continue
            if left_digest == right_digest:
                # Exact duplicates are reported by find_duplicate_hashes.
                continue
            distance = hamming_distance(left_hash, right_hash)
            if distance <= max_distance:
                pairs.append(
                    {
                        "left": left["relative_path"],
                        "right": right["relative_path"],
                        "splits": sorted({left["split"], right["split"]}),
                        "distance": distance,
                    }
                )
    return sorted(pairs, key=lambda item: (item["distance"], item["left"]))


def find_shared_groups(
    metadata: Any,
    group_column: str = "group",
    split_column: str = "split",
) -> list[dict[str, Any]]:
    """Find group ids that appear in more than one split.

    Args:
        metadata: DataFrame or CSV path with one row per image.
        group_column: Column naming the group (person, session, product).
        split_column: Column naming the split.

    Returns:
        List of dictionaries with ``group`` and ``splits``.
    """
    import pandas as pd

    frame = metadata if isinstance(metadata, pd.DataFrame) else pd.read_csv(metadata)
    for column in (group_column, split_column):
        if column not in frame.columns:
            raise ValueError(f"metadata is missing the {column!r} column")
    if frame.empty:
        return []

    shared: list[dict[str, Any]] = []
    for group, rows in frame.groupby(group_column, dropna=False):
        splits = sorted(str(value) for value in rows[split_column].dropna().unique())
        if len(splits) > 1:
            shared.append({"group": str(group), "splits": splits, "count": int(len(rows))})
    return sorted(shared, key=lambda item: item["group"])


def find_filename_label_leakage(
    records: Sequence[dict[str, str]],
    labels: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Find file names that contain their own class label.

    A file called ``defect_0007.png`` inside ``defect/`` tells a model the
    answer if the file name reaches the model as a feature. The class folder is
    the expected place for the label; the file stem is not.

    Args:
        records: Output of :func:`scan_split_files`.
        labels: Optional label list; by default all labels in ``records``.

    Returns:
        List of suspect files with the matched label.
    """
    known_labels = sorted({record["label"] for record in records}) if labels is None else labels
    suspects: list[dict[str, Any]] = []
    for record in records:
        stem = Path(record["path"]).stem.lower()
        for label in known_labels:
            token = str(label).lower().strip()
            if token and token in stem:
                suspects.append(
                    {
                        "relative_path": record["relative_path"],
                        "label": record["label"],
                        "matched_token": token,
                    }
                )
                break
    return suspects


def leakage_audit(
    data_root: str | Path,
    metadata: str | Path | Any | None = None,
    group_column: str = "group",
    split_column: str = "split",
    max_distance: int = 6,
) -> dict[str, Any]:
    """Run all leakage checks and return a JSON-friendly summary.

    Args:
        data_root: Dataset root with split folders.
        metadata: Optional DataFrame or CSV path with group and split columns.
        group_column: Metadata column with group ids.
        split_column: Metadata column with split names.
        max_distance: dHash threshold for near duplicates.

    Returns:
        Dictionary with counts, findings and a ``has_findings`` flag.
    """
    records = scan_split_files(data_root)
    duplicates = find_duplicate_hashes(records)
    near = find_near_duplicates(records, max_distance=max_distance)
    filename_leaks = find_filename_label_leakage(records)
    shared: list[dict[str, Any]] = []
    if metadata is not None:
        shared = find_shared_groups(metadata, group_column, split_column)
    findings = len(duplicates) + len(near) + len(filename_leaks) + len(shared)
    return {
        "data_root": str(data_root),
        "n_images": len(records),
        "duplicates": duplicates,
        "near_duplicates": near,
        "filename_leaks": filename_leaks,
        "shared_groups": shared,
        "findings": findings,
        "has_findings": findings > 0,
    }


def render_leakage_report(audit: dict[str, Any]) -> str:
    """Render a leakage audit dictionary as Markdown."""
    lines = [
        "# Leakage check report",
        "",
        f"Dataset: `{audit['data_root']}`  ",
        f"Images scanned: **{audit['n_images']}**  ",
        f"Findings: **{audit['findings']}**",
        "",
        "## Exact duplicates across splits",
        "",
    ]
    if audit["duplicates"]:
        lines.append("| SHA-256 (first 12) | Splits | Files |")
        lines.append("|---|---|---|")
        for item in audit["duplicates"]:
            files = "<br>".join(f"`{path}`" for path in item["relative_paths"])
            lines.append(f"| `{item['sha256'][:12]}` | {', '.join(item['splits'])} | {files} |")
    else:
        lines.append("No exact duplicate crossed a split.")

    lines.extend(["", "## Near duplicates across splits", ""])
    if audit["near_duplicates"]:
        lines.append("| Distance | Splits | Files |")
        lines.append("|---|---|---|")
        for item in audit["near_duplicates"]:
            lines.append(
                f"| {item['distance']} | {', '.join(item['splits'])} | "
                f"`{item['left']}` / `{item['right']}` |"
            )
    else:
        lines.append("No near duplicate crossed a split at the chosen threshold.")

    lines.extend(["", "## Shared groups", ""])
    if audit["shared_groups"]:
        lines.append("| Group | Splits | Rows |")
        lines.append("|---|---|---|")
        for item in audit["shared_groups"]:
            lines.append(f"| {item['group']} | {', '.join(item['splits'])} | {item['count']} |")
    else:
        lines.append("No group was found in more than one split.")

    lines.extend(["", "## Label names in file names", ""])
    if audit["filename_leaks"]:
        lines.append("| File | Label found in name |")
        lines.append("|---|---|")
        for item in audit["filename_leaks"]:
            lines.append(f"| `{item['relative_path']}` | {item['label']} |")
    else:
        lines.append("No file name contained its own class label.")

    lines.extend(
        [
            "",
            "## How to fix",
            "",
            "1. Split first, then fit normalisation statistics on train only.",
            "2. Hash files before splitting; put every copy in one split.",
            "3. Use a group-aware split (`GroupShuffleSplit`) for people, sessions or products.",
            "4. Rename files with opaque ids so names cannot reveal labels.",
            "5. Run these checks again after every data refresh.",
            "",
        ]
    )
    return "\n".join(lines)


def write_leakage_report(audit: dict[str, Any], path: str | Path) -> Path:
    """Write :func:`render_leakage_report` output to a Markdown file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_leakage_report(audit), encoding="utf-8")
    return destination


def _grouped_images(
    n_per_class: int = 14,
    image_size: int = 24,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create strong-noise images with a weak global class signal.

    Returns:
        ``(images, labels, groups)`` where images are flattened float arrays.
    """
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    groups: list[int] = []
    group_id = 0
    for label in (0, 1):
        for _ in range(n_per_class):
            base = rng.normal(128.0, 45.0, size=(image_size, image_size))
            patch = max(4, image_size // 4)
            if label == 1:
                base[:patch, :patch] += 25.0
            else:
                base[-patch:, -patch:] += 25.0
            for _copy in range(2):
                images.append((base + rng.normal(0.0, 4.0, base.shape)).ravel())
                labels.append(label)
                groups.append(group_id)
            group_id += 1
    return np.asarray(images), np.asarray(labels), np.asarray(groups)


def _knn_accuracy(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    seed: int = 0,
) -> float:
    """Fit a one-nearest-neighbour classifier and return test accuracy."""
    from sklearn.neighbors import KNeighborsClassifier

    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(train_x, train_y)
    return float(model.score(test_x, test_y))


def _scaled(
    train_x: np.ndarray,
    test_x: np.ndarray,
    all_x: np.ndarray,
    use_all_data: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale arrays using statistics from all data or from train only."""
    source = all_x if use_all_data else train_x
    mean = source.mean(axis=0)
    std = source.std(axis=0)
    std[std < 1e-6] = 1.0
    return (train_x - mean) / std, (test_x - mean) / std


def run_leakage_ab(
    out_dir: str | Path | None = None,
    seed: int = 0,
    n_per_class: int = 14,
) -> dict[str, Any]:
    """Compare a leaky random split with a clean group-aware split.

    The images contain a weak global class signal plus strong noise. Each
    "group" is a pair of near-identical frames. A random split places one copy
    in train and one in test, so a nearest-neighbour model can memorise it. The
    clean split keeps every group on one side and fits normalisation on train
    only.

    Args:
        out_dir: Optional folder for ``leakage_ab.json`` and a comparison plot.
        seed: Random seed.
        n_per_class: Number of groups per class.

    Returns:
        Dictionary with both accuracies, the inflation and the split sizes.
    """
    import json

    images, labels, groups = _grouped_images(n_per_class=n_per_class, seed=seed)
    unique_groups = np.unique(groups)
    group_labels = {int(group): int(labels[groups == group][0]) for group in unique_groups}

    # Leaky: sort within each group, first copy train, second copy test.
    leaky_train: list[int] = []
    leaky_test: list[int] = []
    for group in unique_groups:
        members = np.flatnonzero(groups == group)
        leaky_train.append(int(members[0]))
        leaky_test.append(int(members[1]))

    # Clean: hold out whole groups, keeping both classes represented.
    rng = np.random.default_rng(seed + 7)
    held_out: list[int] = []
    for label in (0, 1):
        candidates = [int(g) for g in unique_groups if group_labels[int(g)] == label]
        rng.shuffle(candidates)
        held_out.extend(candidates[: max(1, len(candidates) // 4)])
    clean_test_groups = set(held_out)
    clean_train = [int(i) for i in range(len(labels)) if int(groups[i]) not in clean_test_groups]
    clean_test = [int(i) for i in range(len(labels)) if int(groups[i]) in clean_test_groups]

    leaky_x_train, leaky_x_test = _scaled(
        images[leaky_train], images[leaky_test], images, use_all_data=True
    )
    clean_x_train, clean_x_test = _scaled(
        images[clean_train], images[clean_test], images, use_all_data=False
    )

    leaky_accuracy = _knn_accuracy(
        leaky_x_train, labels[leaky_train], leaky_x_test, labels[leaky_test], seed
    )
    clean_accuracy = _knn_accuracy(
        clean_x_train, labels[clean_train], clean_x_test, labels[clean_test], seed
    )
    result = {
        "seed": seed,
        "n_groups": int(unique_groups.size),
        "leaky": {
            "train_images": len(leaky_train),
            "test_images": len(leaky_test),
            "accuracy": round(leaky_accuracy, 4),
            "normalisation": "all images",
            "groups_shared_between_splits": int(len(unique_groups)),
        },
        "clean": {
            "train_images": len(clean_train),
            "test_images": len(clean_test),
            "accuracy": round(clean_accuracy, 4),
            "normalisation": "training images only",
            "groups_shared_between_splits": 0,
        },
        "inflation": round(leaky_accuracy - clean_accuracy, 4),
        "lesson": (
            "The leaky score is higher because copies of test images were in "
            "training. The clean score is the honest estimate."
        ),
    }

    if out_dir is not None:
        destination = Path(out_dir)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "leakage_ab.json").open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        _plot_leakage_ab(result, destination / "leakage_ab.png")
    return result


def _plot_leakage_ab(result: dict[str, Any], path: str | Path) -> Path:
    """Draw the leaky versus clean accuracy bars."""
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    set_style()
    fig, axis = plt.subplots(figsize=(6, 3.6))
    names = [
        "Leaky split\n(duplicates + all-data stats)",
        "Clean split\n(group-aware, train stats)",
    ]
    values = [result["leaky"]["accuracy"], result["clean"]["accuracy"]]
    bars = axis.bar(names, values, color=[PALETTE[1], PALETTE[0]], width=0.55)
    axis.bar_label(bars, fmt="%.2f", padding=3)
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("test accuracy")
    axis.set_title("Leakage inflates the score")
    axis.text(
        0.5,
        -0.32,
        f"Inflation: +{result['inflation']:.2f}",
        ha="center",
        transform=axis.transAxes,
        fontsize=11,
    )
    return save_figure(fig, path)


def create_leaky_demo(
    data_root: str | Path,
    metadata_path: str | Path | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Write a small dataset with planted duplicates, groups and name leaks.

    The layout is ``root/train|val|test/<class>/<file>.png``. Each group has a
    train copy and a test copy, and each file name contains its class label.
    Metadata records the group id for every image.

    Args:
        data_root: Destination ImageFolder root.
        metadata_path: Optional CSV destination. Defaults to
            ``<data_root>/meta.csv``.
        seed: Random seed.

    Returns:
        Dictionary with ``root``, ``meta_path``, counts and planted leak counts.
    """
    import pandas as pd
    from PIL import Image

    rng = np.random.default_rng(seed)
    root = Path(data_root)
    if root.exists():
        import shutil

        shutil.rmtree(root)
    labels = ("cardboard", "plastic")
    rows: list[dict[str, Any]] = []
    group_id = 0
    cameras = ("phone", "dslr", "webcam")
    lighting = ("bright", "dim")
    for class_index, label in enumerate(labels):
        for _variant_index in range(8):
            base = rng.normal(128.0, 30.0, size=(32, 32))
            if class_index == 1:
                base[:8, :8] += 45.0
            else:
                base[-8:, -8:] += 45.0
            # One noisy frame, saved twice so the copies are byte-identical.
            frame = np.clip(base + rng.normal(0.0, 3.0, base.shape), 0, 255).astype(np.uint8)
            for copy_index in range(2):
                split = "train" if copy_index == 0 else "test"
                folder = root / split / label
                folder.mkdir(parents=True, exist_ok=True)
                name = f"{label}_g{group_id:02d}_copy{copy_index}.png"
                Image.fromarray(frame).save(folder / name)
                rows.append(
                    {
                        "image_id": f"{split}/{label}/{name}",
                        "split": split,
                        "label": label,
                        "group": f"g{group_id:02d}",
                        "camera": cameras[(group_id + copy_index) % len(cameras)],
                        "lighting": lighting[copy_index % len(lighting)],
                    }
                )
            group_id += 1
        # A few near-duplicates with a small brightness change (different hash).
        for extra in range(2):
            source = root / "train" / label / f"{label}_g{group_id - 8 + extra:02d}_copy0.png"
            if source.exists():
                with Image.open(source) as image:
                    brighter = image.point(lambda value: min(255, int(value * 1.06)))
                folder = root / "val" / label
                folder.mkdir(parents=True, exist_ok=True)
                name = f"{label}_near_{extra}.png"
                brighter.save(folder / name)
                rows.append(
                    {
                        "image_id": f"val/{label}/{name}",
                        "split": "val",
                        "label": label,
                        "group": f"near-{label}-{extra}",
                        "camera": "phone",
                        "lighting": "dim",
                    }
                )

    destination_meta = Path(metadata_path) if metadata_path else root / "meta.csv"
    destination_meta.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(destination_meta, index=False)
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    logger.info("Wrote planted-leak demo to %s", root)
    return {
        "root": str(root),
        "meta_path": str(destination_meta),
        "counts": counts,
        "planted_duplicate_groups": group_id,
        "planted_near_duplicates": 4,
    }
