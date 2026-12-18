"""Measure class imbalance and compare five remedies.

The demo dataset is 95/5: many normal images and few defective ones. A model
can reach 95% accuracy by predicting "normal" every time, so accuracy alone is
not enough. The experiment reports per-class recall, macro-F1 and confusion
matrices for:

* baseline cross-entropy,
* class-weighted loss,
* ``WeightedRandomSampler``,
* minority oversampling after the split,
* augmentation of minority images only.

Oversampling is applied to the training split only. Copying rare images before
the split would put the same image in test and inflate the score.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CLASSES = ("normal", "defect")
DEFAULT_VARIANTS = (
    "baseline",
    "class_weight",
    "weighted_sampler",
    "oversample",
    "minority_augment",
)


def _write_split(
    root: Path,
    split: str,
    class_counts: dict[str, int],
    size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Write one split of synthetic images and return metadata rows.

    Both classes share the same background and shape. The rare class carries a
    small red patch (a "defect"), a deliberately weak signal that a model can
    learn only if it pays attention to the minority class.
    """
    from labkit.data import make_synthetic_image
    from PIL import ImageDraw

    split_offsets = {"train": 0, "val": 50_000, "test": 100_000}
    split_seed = seed + split_offsets.get(split, 0)
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(split_seed)
    cameras = np.array(["phone", "dslr", "webcam"])
    lighting = np.array(["bright", "dim", "backlit"])
    for class_index, (label, count) in enumerate(class_counts.items()):
        folder = root / split / label
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = make_synthetic_image(
                size=size,
                class_index=0,
                seed=split_seed + index + class_index * 1000,
            )
            if class_index == 1:
                pad = max(3, size // 8)
                centre = size // 2
                ImageDraw.Draw(image).rectangle(
                    (centre - pad, centre - pad, centre + pad, centre + pad),
                    fill=(230, 40, 40),
                )
            # Opaque ids: the file name must not reveal the class.
            name = f"img_{class_index}_{index:04d}.png"
            image.save(folder / name)
            rows.append(
                {
                    "image_id": f"{split}/{label}/{name}",
                    "split": split,
                    "label": label,
                    "camera": str(rng.choice(cameras)),
                    "lighting": str(rng.choice(lighting)),
                }
            )
    return rows


def make_imbalanced_imagefolder(
    root: str | Path = "data",
    majority: int = 400,
    minority: int = 20,
    classes: Sequence[str] = DEFAULT_CLASSES,
    image_size: int = 48,
    seed: int = 42,
) -> dict[str, Any]:
    """Write a 95/5-style train/val/test ImageFolder plus ``meta.csv``.

    Args:
        root: Destination folder containing ``train|val|test`` and
            ``meta.csv``.
        majority: Number of majority-class images in total.
        minority: Number of minority-class images in total.
        classes: Class names, majority first.
        image_size: Image side length in pixels.
        seed: Random seed.

    Returns:
        Dictionary with ``root``, ``counts`` (split -> class -> count),
        ``meta_path`` and the minority fraction.
    """
    if len(classes) != 2:
        raise ValueError("this demo expects exactly two class names")
    if majority <= 0 or minority <= 0:
        raise ValueError("class counts must be positive")
    if minority >= majority:
        raise ValueError("minority must be smaller than majority")

    import pandas as pd

    destination = Path(root)
    split_fractions = {"train": 0.7, "val": 0.15, "test": 0.15}
    rows: list[dict[str, Any]] = []
    counts: dict[str, dict[str, int]] = {}
    totals = {classes[0]: majority, classes[1]: minority}
    for split, fraction in split_fractions.items():
        class_counts = {
            label: max(1, int(round(total * fraction))) for label, total in totals.items()
        }
        counts[split] = class_counts
        rows.extend(_write_split(destination, split, class_counts, image_size, seed))

    meta_path = destination / "meta.csv"
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    n_total = majority + minority
    logger.info(
        "Wrote imbalanced dataset to %s (minority fraction %.3f)", destination, minority / n_total
    )
    return {
        "root": str(destination),
        "meta_path": str(meta_path),
        "counts": counts,
        "minority_fraction": round(minority / n_total, 4),
    }


def class_weights_from_counts(
    counts: Sequence[int] | dict[str, int],
    device: str | None = None,
) -> Any:
    """Return inverse-frequency class weights ``n / (k * count)``.

    Args:
        counts: Count per class, ordered by class index, or a mapping.
        device: Optional torch device string for the returned tensor.

    Returns:
        A 1-D ``torch.Tensor`` of weights.
    """
    import torch

    values = np.asarray(list(counts.values()) if isinstance(counts, dict) else counts, dtype=float)
    if values.size == 0:
        raise ValueError("counts must not be empty")
    if np.any(values <= 0):
        raise ValueError("every class needs at least one example")
    weights = values.sum() / (values.size * values)
    tensor = torch.tensor(weights, dtype=torch.float32)
    return tensor if device is None else tensor.to(device)


def make_weighted_sampler(targets: Sequence[int], seed: int = 42) -> Any:
    """Return a ``WeightedRandomSampler`` that balances classes.

    Args:
        targets: Class index for every training example.
        seed: Seed for the sampler generator.

    Returns:
        A sampler with ``num_samples == len(targets)`` and replacement on.
    """
    import torch
    from torch.utils.data import WeightedRandomSampler

    labels = np.asarray(list(targets), dtype=int)
    if labels.size == 0:
        raise ValueError("targets must not be empty")
    counts = Counter(labels.tolist())
    weights = np.asarray([1.0 / counts[int(label)] for label in labels], dtype=np.float64)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
        generator=generator,
    )


def oversample_indices(
    targets: Sequence[int],
    seed: int = 42,
) -> list[int]:
    """Duplicate minority indices until all classes have equal counts.

    Apply this to training targets only, after the split. The original indices
    are always kept, so no training image is lost.

    Args:
        targets: Class index for every training example.
        seed: Random seed used for repeated draws.

    Returns:
        Index list containing every original index plus minority repeats.
    """
    labels = np.asarray(list(targets), dtype=int)
    if labels.size == 0:
        raise ValueError("targets must not be empty")
    counts = Counter(labels.tolist())
    target_count = max(counts.values())
    rng = np.random.default_rng(seed)
    indices = list(range(labels.size))
    for label, count in sorted(counts.items()):
        candidates = np.flatnonzero(labels == label)
        missing = target_count - count
        if missing > 0:
            extra = rng.choice(candidates, size=missing, replace=True)
            indices.extend(int(index) for index in extra)
    rng.shuffle(indices)
    return indices


def class_balance_ratio(counts: Sequence[int] | dict[str, int]) -> float:
    """Return ``smallest count / largest count`` (1.0 means balanced)."""
    values = np.asarray(list(counts.values()) if isinstance(counts, dict) else counts, dtype=float)
    if values.size == 0 or values.max() <= 0:
        raise ValueError("counts must be positive")
    return float(values.min() / values.max())


class MinorityAugmentDataset:
    """Wrap an ImageFolder and augment only minority-class training images."""

    def __init__(
        self,
        base: Any,
        minority_label: int,
        plain_transform: Any,
        augment_transform: Any,
    ) -> None:
        """Store the base dataset and the two transform pipelines."""
        self.base = base
        self.minority_label = int(minority_label)
        self.plain_transform = plain_transform
        self.augment_transform = augment_transform

    def __len__(self) -> int:
        """Return the number of images."""
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        """Load one image and apply the transform chosen by its label."""
        from PIL import Image

        path, target = self.base.samples[index]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        transform = (
            self.augment_transform if int(target) == self.minority_label else self.plain_transform
        )
        return transform(rgb), int(target)


def _evaluate(
    model: Any,
    loader: Any,
    device: Any,
    classes: Sequence[str],
    data_root: Path,
) -> dict[str, Any]:
    """Evaluate a model and return metrics plus one row per test image."""
    import torch
    from sklearn.metrics import confusion_matrix, f1_score, recall_score

    model.eval()
    rows: list[dict[str, Any]] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted = probabilities.max(dim=1)
            y_true.extend(int(value) for value in labels)
            y_pred.extend(int(value) for value in predicted.cpu())
            for value, prediction, score in zip(
                labels, predicted.cpu(), confidence.cpu(), strict=False
            ):
                rows.append(
                    {
                        "y_true_index": int(value),
                        "y_pred_index": int(prediction),
                        "confidence": round(float(score), 4),
                    }
                )

    supports = Counter(y_true)
    recalls = recall_score(
        y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    return {
        "accuracy": round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class_recall": {
            name: round(float(recalls[index]), 4) for index, name in enumerate(classes)
        },
        "support": {name: int(supports.get(index, 0)) for index, name in enumerate(classes)},
        "confusion_matrix": matrix.tolist(),
        "rows": rows,
    }


def _train_variant(
    data_root: Path,
    variant: str,
    epochs: int,
    image_size: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: str | None,
) -> dict[str, Any]:
    """Train one imbalance recipe on an existing dataset."""
    import torch
    from labkit import get_device, set_seed
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import ImageFolder

    from rai.regularisation import _run_epoch, _tiny_cnn, build_transforms

    if variant not in DEFAULT_VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; choose from {DEFAULT_VARIANTS}")
    set_seed(seed)
    chosen_device = get_device(device)

    plain_transform = build_transforms(image_size)
    augment_transform = build_transforms(image_size, augment=True)
    if variant == "minority_augment":
        base_train = ImageFolder(data_root / "train", transform=None)
        counts = Counter(base_train.targets)
        minority_label = int(min(counts, key=counts.get))
        train_dataset: Any = MinorityAugmentDataset(
            base_train, minority_label, plain_transform, augment_transform
        )
        targets = list(base_train.targets)
    else:
        train_dataset = ImageFolder(data_root / "train", transform=plain_transform)
        targets = list(train_dataset.targets)

    test_dataset = ImageFolder(data_root / "test", transform=plain_transform)
    classes = list(test_dataset.classes)
    counts = Counter(targets)
    class_counts = [counts.get(index, 0) for index in range(len(classes))]

    generator = torch.Generator().manual_seed(seed)
    sampler = None
    indices: list[int] | None = None
    if variant == "weighted_sampler":
        sampler = make_weighted_sampler(targets, seed=seed)
    elif variant == "oversample":
        indices = oversample_indices(targets, seed=seed)
        train_dataset = Subset(train_dataset, indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
        generator=generator if sampler is None else None,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = _tiny_cnn(len(classes)).to(chosen_device)
    weight_tensor = None
    if variant == "class_weight":
        weight_tensor = class_weights_from_counts(class_counts, device=str(chosen_device))
    criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    from labkit import resolve_precision

    scaler = resolve_precision("auto", chosen_device).grad_scaler()

    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model, train_loader, criterion, optimizer, chosen_device, scaler
        )
        metrics = _evaluate(model, test_loader, chosen_device, classes, data_root)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_accuracy, 4),
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"],
            }
        )
        logger.info(
            "%s epoch %d: loss %.3f, test acc %.3f, macro-F1 %.3f",
            variant,
            epoch,
            train_loss,
            metrics["accuracy"],
            metrics["macro_f1"],
        )

    final = _evaluate(model, test_loader, chosen_device, classes, data_root)
    return {
        "variant": variant,
        "classes": classes,
        "train_counts": {name: int(class_counts[index]) for index, name in enumerate(classes)},
        "train_instances": len(targets) if variant != "oversample" else len(indices or []),
        "class_weights": (
            [round(float(value), 3) for value in weight_tensor.tolist()]
            if weight_tensor is not None
            else None
        ),
        "history": history,
        "accuracy": final["accuracy"],
        "macro_f1": final["macro_f1"],
        "per_class_recall": final["per_class_recall"],
        "support": final["support"],
        "confusion_matrix": final["confusion_matrix"],
        "rows": final["rows"],
        "test_image_ids": [
            Path(path).relative_to(data_root).as_posix() for path, _ in test_dataset.samples
        ],
    }


def _plots(results: Sequence[dict[str, Any]], path: str | Path) -> Path:
    """Draw per-class recall and macro-F1 for every variant."""
    import matplotlib.pyplot as plt
    from labkit.plotting import PALETTE, save_figure, set_style

    set_style()
    classes = results[0]["classes"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    width = 0.8 / len(results)
    positions = np.arange(len(classes))
    for index, result in enumerate(results):
        recalls = [result["per_class_recall"][name] for name in classes]
        axes[0].bar(
            positions + index * width,
            recalls,
            width=width,
            label=result["variant"],
            color=PALETTE[index % len(PALETTE)],
        )
    axes[0].set_xticks(positions + width * (len(results) - 1) / 2)
    axes[0].set_xticklabels(classes)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("recall")
    axes[0].set_title("Per-class recall (the rare class matters most)")
    axes[0].legend(fontsize=8)

    axes[1].bar(
        [result["variant"] for result in results],
        [result["macro_f1"] for result in results],
        color=PALETTE[: len(results)],
    )
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("macro-F1")
    axes[1].set_title("Macro-F1 treats both classes equally")
    axes[1].tick_params(axis="x", rotation=20)
    fig.suptitle("Imbalance remedies on a 95/5 dataset")
    return save_figure(fig, path)


def run_imbalance_experiment(
    data_root: str | Path,
    out_dir: str | Path,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    epochs: int = 3,
    image_size: int = 48,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device: str | None = None,
    majority: int = 400,
    minority: int = 20,
) -> dict[str, Any]:
    """Run all imbalance variants and write metrics, predictions and a figure.

    Args:
        data_root: Folder containing the imbalanced dataset. Created when
            missing.
        out_dir: Destination for CSV files, JSON metrics and the figure.
        variants: Recipe names to compare.
        epochs: Epochs per recipe.
        image_size: Input image side length.
        batch_size: Batch size.
        learning_rate: AdamW learning rate.
        seed: Random seed.
        device: Optional device override.
        majority: Majority count used when creating the dataset.
        minority: Minority count used when creating the dataset.

    Returns:
        Dictionary with ``results`` and written ``paths``.
    """
    import pandas as pd
    from labkit import describe_hardware, get_device, peak_memory_gb, write_run_summary

    root = Path(data_root)
    meta_path = root / "meta.csv"
    if not (root / "train").is_dir() or not meta_path.exists():
        make_imbalanced_imagefolder(
            root,
            majority=majority,
            minority=minority,
            image_size=image_size,
            seed=seed,
        )

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for variant in variants:
        result = _train_variant(
            root,
            variant,
            epochs=epochs,
            image_size=image_size,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed,
            device=device,
        )
        results.append(result)

        predictions = pd.DataFrame(
            {
                "image_id": result["test_image_ids"],
                "y_true": [result["classes"][row["y_true_index"]] for row in result["rows"]],
                "y_pred": [result["classes"][row["y_pred_index"]] for row in result["rows"]],
                "confidence": [row["confidence"] for row in result["rows"]],
            }
        )
        predictions["correct"] = predictions["y_true"] == predictions["y_pred"]
        predictions.to_csv(destination / f"predictions_{variant}.csv", index=False)
        if variant == "baseline" or not (destination / "predictions.csv").exists():
            predictions.to_csv(destination / "predictions.csv", index=False)

    table_rows = []
    for result in results:
        minority_class = min(result["classes"], key=lambda name: result["train_counts"][name])
        table_rows.append(
            {
                "variant": result["variant"],
                "accuracy": result["accuracy"],
                "macro_f1": result["macro_f1"],
                "minority_class": minority_class,
                "minority_recall": result["per_class_recall"][minority_class],
                "majority_recall": result["per_class_recall"][
                    max(result["classes"], key=lambda name: result["train_counts"][name])
                ],
                "train_instances": result["train_instances"],
            }
        )
    table_path = destination / "results.csv"
    pd.DataFrame(table_rows).to_csv(table_path, index=False)

    matrices = {
        result["variant"]: {
            "classes": result["classes"],
            "matrix": result["confusion_matrix"],
        }
        for result in results
    }
    import json

    (destination / "confusion_matrices.json").write_text(
        json.dumps(matrices, indent=2), encoding="utf-8"
    )
    figure_path = _plots(results, destination / "imbalance_results.png")

    hardware = describe_hardware()
    summary_path = write_run_summary(
        destination,
        device=str(get_device(device)),
        gpu_name=hardware.get("gpu_name"),
        peak_memory_gb=peak_memory_gb(),
        batch_size=batch_size,
        image_size=image_size,
        epochs=epochs,
        seconds=round(time.perf_counter() - started, 2),
        metrics={row["variant"]: row["macro_f1"] for row in table_rows},
        config={
            "majority": majority,
            "minority": minority,
            "variants": list(variants),
            "seed": seed,
        },
        extra={"experiment": "imbalance", "table": table_rows},
    )

    baseline = next(
        (row for row in table_rows if row["variant"] == "baseline"),
        table_rows[0],
    )
    best = max(table_rows, key=lambda row: row["minority_recall"])
    findings = "\n".join(
        [
            "# Imbalance experiment findings",
            "",
            f"- Baseline accuracy: **{baseline['accuracy']:.2%}**, "
            f"minority recall: **{baseline['minority_recall']:.2%}**, "
            f"macro-F1: **{baseline['macro_f1']:.2f}**.",
            f"- Best minority recall: **{best['variant']}** at "
            f"**{best['minority_recall']:.2%}** (macro-F1 {best['macro_f1']:.2f}).",
            "- Accuracy alone hides a rare-class failure; report per-class recall and macro-F1.",
            "- Oversampling was applied after the split; test data was never duplicated.",
            "",
        ]
    )
    findings_path = destination / "findings.md"
    findings_path.write_text(findings, encoding="utf-8")
    logger.info("Imbalance experiment wrote %s", table_path)
    return {
        "results": results,
        "table": table_rows,
        "paths": {
            "table": str(table_path),
            "figure": str(figure_path),
            "predictions": str(destination / "predictions.csv"),
            "meta": str(meta_path),
            "findings": str(findings_path),
            "run_summary": str(summary_path),
        },
    }
