"""Evaluate the saved model once, then regenerate the report from predictions.

The first run (``python -m src.evaluate``) loads ``models/best.pt``, predicts the
test split, saves ``reports/predictions.csv`` and ``reports/metrics.json``, and
draws the figures. Later runs (``python -m src.evaluate --report-only``) rebuild
the evaluation report, model card and figures from the saved predictions without
touching the model or the test images again.
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Any

import labkit
import matplotlib.pyplot as plt
import numpy as np
import torch
from labkit.plotting import save_figure, set_style
from PIL import Image
from sklearn.metrics import f1_score, log_loss
from torch import nn
from torchvision import datasets

from src.data import build_transforms
from src.models import build_model
from src.utils import (
    Timer,
    apply_smoke_overrides,
    bootstrap_ci,
    classification_metrics,
    load_checkpoint,
    load_config,
    project_path,
    read_experiment_log,
    read_json,
    update_experiment_log,
    utc_now,
    write_json,
)

LOGGER = logging.getLogger(__name__)
PREDICTION_FIELDS = ["image", "true_label", "pred_label", "confidence"]


def load_model(
    meta_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from metadata and load its saved weights.

    Args:
        meta_path: ``models/model_meta.json``; defaults to the project file.
        checkpoint_path: ``models/best.pt``; defaults to the project file.
        device: Device used for inference.

    Returns:
        Tuple of the model in evaluation mode and its metadata.

    Raises:
        FileNotFoundError: If the metadata or checkpoint is missing.
        ValueError: If the class list or state dictionary does not match.
    """
    meta_file = Path(meta_path) if meta_path else project_path("models", "model_meta.json")
    checkpoint_file = (
        Path(checkpoint_path) if checkpoint_path else project_path("models", "best.pt")
    )
    if not meta_file.exists():
        raise FileNotFoundError(
            f"Missing {meta_file}. Run `python -m src.train --smoke` (or the full training) first."
        )
    meta = read_json(meta_file)
    classes = list(meta.get("classes", []))
    if len(classes) < 2:
        raise ValueError("model_meta.json must list at least two classes")
    model = build_model(
        name=str(meta.get("model_name", "smallcnn")),
        num_classes=len(classes),
        pretrained=False,
    )
    payload = load_checkpoint(checkpoint_file, map_location="cpu")
    state = payload.get("state_dict", payload)
    model.load_state_dict(state)
    target_device = device or labkit.get_device()
    model.to(target_device)
    model.eval()
    return model, meta


@torch.no_grad()
def predict_split(
    model: nn.Module,
    config: dict[str, Any],
    split: str = "test",
    device: torch.device | None = None,
    expected_classes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Predict every image in one split and return one row per image.

    Args:
        model: Trained model in evaluation mode.
        config: Resolved project configuration.
        split: ``train``, ``val`` or ``test``.
        device: Inference device.
        expected_classes: Class order saved in ``model_meta.json``.

    Returns:
        Rows with ``image`` (relative path), labels, confidence and one
        ``prob_<class>`` column per class.

    Raises:
        ValueError: If the dataset class order differs from the checkpoint.
    """
    target_device = device or labkit.get_device()
    root = project_path(str(config["data"]["root"]))
    folder = root / split
    if not folder.exists():
        raise FileNotFoundError(f"Missing split folder {folder}. Run `python -m src.data` first.")
    image_size = int(config["data"].get("image_size", 224))
    dataset = datasets.ImageFolder(folder, transform=build_transforms(image_size, train=False))
    classes = list(dataset.classes)
    if expected_classes and classes != list(expected_classes):
        raise ValueError(
            f"Class order mismatch: dataset has {classes}, model expects {expected_classes}. "
            "Retrain or point --data at the matching dataset."
        )

    model.eval()
    rows: list[dict[str, Any]] = []
    batch_size = 32
    for start in range(0, len(dataset), batch_size):
        indices = list(range(start, min(start + batch_size, len(dataset))))
        images = torch.stack([dataset[index][0] for index in indices]).to(target_device)
        logits = model(images)
        probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()
        for position, index in enumerate(indices):
            path, target = dataset.samples[index]
            relative = Path(path).resolve().relative_to(root.resolve()).as_posix()
            scores = probabilities[position]
            predicted = int(np.argmax(scores))
            row: dict[str, Any] = {
                "image": relative,
                "true_label": classes[int(target)],
                "pred_label": classes[predicted],
                "confidence": float(scores[predicted]),
            }
            for class_index, class_name in enumerate(classes):
                row[f"prob_{class_name}"] = float(scores[class_index])
            rows.append(row)
    LOGGER.info("Predicted %d %s images", len(rows), split)
    return rows


def save_predictions(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write prediction rows to CSV, one header per class probability."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(PREDICTION_FIELDS)
    for key in rows[0]:
        if key.startswith("prob_") and key not in fields:
            fields.append(key)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    return destination


def load_predictions(path: str | Path) -> list[dict[str, Any]]:
    """Read a prediction CSV written by :func:`save_predictions`.

    Args:
        path: CSV path.

    Returns:
        Rows with numeric confidence and probability values.

    Raises:
        FileNotFoundError: If the file is missing.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Missing {source}. Run `python -m src.evaluate --smoke` (or the full evaluation) first."
        )
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row["confidence"] = float(row["confidence"])
            for key in list(row):
                if key.startswith("prob_"):
                    row[key] = float(row[key])
            rows.append(row)
    return rows


def metrics_from_rows(
    rows: list[dict[str, Any]],
    class_names: list[str],
    meta: dict[str, Any] | None = None,
    dataset_label: str | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point metrics, bootstrap intervals and per-class scores.

    Args:
        rows: Prediction rows.
        class_names: Class names in label order.
        meta: Optional model metadata copied into the result.
        dataset_label: Human-readable dataset name.
        n_resamples: Bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        JSON-serialisable metrics dictionary.
    """
    if not rows:
        raise ValueError("No predictions to evaluate")
    index = {name: position for position, name in enumerate(class_names)}
    y_true = np.asarray([index[row["true_label"]] for row in rows], dtype=int)
    y_pred = np.asarray([index[row["pred_label"]] for row in rows], dtype=int)

    base = classification_metrics(y_true, y_pred, class_names)
    accuracy = bootstrap_ci(
        y_true,
        y_pred,
        lambda truth, pred: float(np.mean(truth == pred)),
        n_resamples=n_resamples,
        seed=seed,
    )
    macro = bootstrap_ci(
        y_true,
        y_pred,
        lambda truth, pred: float(
            f1_score(
                truth, pred, labels=list(range(len(class_names))), average="macro", zero_division=0
            )
        ),
        n_resamples=n_resamples,
        seed=seed,
    )
    probability_matrix = np.asarray(
        [[float(row[f"prob_{name}"]) for name in class_names] for row in rows], dtype=float
    )
    probability_matrix = probability_matrix / probability_matrix.sum(axis=1, keepdims=True)
    loss = float(log_loss(y_true, probability_matrix, labels=list(range(len(class_names)))))

    class_probability = probability_matrix[np.arange(len(y_true)), y_true]
    return {
        "generated_utc": utc_now(),
        "dataset": dataset_label or (meta or {}).get("dataset", "unknown"),
        "model_name": (meta or {}).get("model_name", "unknown"),
        "model_version": (meta or {}).get("created_utc"),
        "checkpoint_sha256": (meta or {}).get("checkpoint_sha256"),
        "image_size": (meta or {}).get("image_size"),
        "classes": list(class_names),
        "n_test": int(len(rows)),
        "accuracy": base["accuracy"],
        "accuracy_ci95": [accuracy[1], accuracy[2]],
        "macro_f1": base["macro_f1"],
        "macro_f1_ci95": [macro[1], macro[2]],
        "weighted_f1": base["weighted_f1"],
        "log_loss": loss,
        "mean_confidence": float(np.mean([row["confidence"] for row in rows])),
        "mean_confidence_true_class": float(np.mean(class_probability)),
        "per_class": base["per_class"],
        "confusion_matrix": base["confusion_matrix"],
        "bootstrap": {"n_resamples": n_resamples, "seed": seed, "confidence": 0.95},
    }


def _figures_dir() -> Path:
    """Create and return ``reports/figures``."""
    folder = project_path("reports", "figures")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def plot_confusion(matrix: list[list[int]], class_names: list[str], path: Path) -> Path:
    """Draw a labelled confusion matrix."""
    set_style()
    values = np.asarray(matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    image = ax.imshow(values, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix (test split)")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            colour = "white" if values[row, column] > values.max() / 2 else "black"
            ax.text(column, row, str(values[row, column]), ha="center", va="center", color=colour)
    return save_figure(fig, path)


def plot_per_class(per_class: list[dict[str, Any]], path: Path) -> Path:
    """Draw precision, recall and F1 for every class."""
    set_style()
    names = [entry["class"] for entry in per_class]
    positions = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for offset, metric in enumerate(("precision", "recall", "f1")):
        values = [entry[metric] for entry in per_class]
        ax.bar(positions + (offset - 1) * width, values, width=width, label=metric.title())
    ax.set_xticks(positions, names)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-class metrics")
    ax.legend(loc="lower right")
    return save_figure(fig, path)


def plot_confidences(rows: list[dict[str, Any]], path: Path) -> Path:
    """Compare the confidence of correct and incorrect predictions."""
    set_style()
    correct = [row["confidence"] for row in rows if row["true_label"] == row["pred_label"]]
    wrong = [row["confidence"] for row in rows if row["true_label"] != row["pred_label"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    bins = np.linspace(0.0, 1.0, 11)
    ax.hist(correct, bins=bins, alpha=0.75, label=f"correct (n={len(correct)})", color="#2e75b6")
    ax.hist(wrong, bins=bins, alpha=0.75, label=f"incorrect (n={len(wrong)})", color="#c55a11")
    ax.set_xlabel("Confidence of the predicted class")
    ax.set_ylabel("Number of images")
    ax.set_title("Confidence on correct and incorrect predictions")
    ax.legend()
    return save_figure(fig, path)


def plot_calibration(rows: list[dict[str, Any]], path: Path, bins: int = 5) -> Path:
    """Draw a simple reliability diagram with ``bins`` confidence groups."""
    set_style()
    confidences = np.asarray([row["confidence"] for row in rows], dtype=float)
    correct = np.asarray(
        [1.0 if row["true_label"] == row["pred_label"] else 0.0 for row in rows], dtype=float
    )
    edges = np.linspace(0.0, 1.0, bins + 1)
    centres: list[float] = []
    observed: list[float] = []
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (confidences >= lower) & (
            confidences < upper if index < bins - 1 else confidences <= upper
        )
        if mask.any():
            centres.append(float(confidences[mask].mean()))
            observed.append(float(correct[mask].mean()))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#7f7f7f", label="perfect calibration")
    if centres:
        ax.plot(centres, observed, marker="o", color="#1f4e79", label="model")
    ax.set_xlabel("Mean confidence in bin")
    ax.set_ylabel("Observed accuracy in bin")
    ax.set_title("Reliability diagram (test split)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower right")
    return save_figure(fig, path)


def plot_samples(
    rows: list[dict[str, Any]], data_root: Path, path: Path, limit: int = 8
) -> Path | None:
    """Draw a grid of test images with true label, prediction and confidence.

    Returns:
        The written figure, or ``None`` when the source images are no longer on
        disk (for example on a fresh clone that has not rebuilt the dataset).
    """
    set_style()
    available: list[tuple[dict[str, Any], Path]] = []
    for row in rows:
        image_path = data_root / str(row["image"])
        if image_path.exists():
            available.append((row, image_path))
        if len(available) >= limit:
            break
    if not available:
        LOGGER.warning(
            "No test images found under %s; skipping the sample-prediction figure.",
            data_root,
        )
        return None

    columns = min(4, len(available))
    rows_count = max(1, (len(available) + columns - 1) // columns)
    fig, axes = plt.subplots(rows_count, columns, figsize=(2.7 * columns, 3.0 * rows_count))
    axes_list = np.atleast_1d(axes).ravel()
    for axis in axes_list:
        axis.axis("off")
    for axis, (row, image_path) in zip(axes_list, available, strict=False):
        with Image.open(image_path) as image:
            axis.imshow(image.convert("RGB"))
        is_correct = row["true_label"] == row["pred_label"]
        title_colour = "#2e7d32" if is_correct else "#c62828"
        axis.set_title(
            f"true: {row['true_label']}\npred: {row['pred_label']} ({row['confidence']:.2f})",
            fontsize=8,
            color=title_colour,
        )
        axis.axis("on")
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Test predictions (green = correct, red = wrong)", fontsize=10)
    return save_figure(fig, path)


def _pct(value: float | None) -> str:
    """Format a fraction as a percentage with one decimal."""
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.1f}%"


def _interval(low: float, high: float) -> str:
    """Format a confidence interval as ``low% to high%``."""
    return f"{_pct(low)} to {_pct(high)}"


def _experiment_table(rows: list[dict[str, str]], limit: int = 6) -> str:
    """Render the experiment log as a markdown table sorted by validation accuracy."""
    if not rows:
        return "_No experiment rows yet. Run `python -m src.tune --smoke`._"

    def sort_key(row: dict[str, str]) -> tuple[float, float]:
        try:
            accuracy = float(row.get("val_accuracy") or -1.0)
        except ValueError:
            accuracy = -1.0
        try:
            loss = float(row.get("val_loss") or float("inf"))
        except ValueError:
            loss = float("inf")
        return accuracy, -loss

    lines = [
        "| Run | Model | Image | Batch | Epochs | LR | Val acc | Test acc |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=sort_key, reverse=True)[:limit]:
        test_value = row.get("test_accuracy", "")
        try:
            test_text = _pct(float(test_value))
        except (TypeError, ValueError):
            test_text = "not evaluated"
        lines.append(
            "| {run} | {model} | {image_size} | {batch_size} | {epochs} | {lr} | {val} | {test} |".format(
                run=row.get("run", ""),
                model=row.get("model", ""),
                image_size=row.get("image_size", ""),
                batch_size=row.get("batch_size", ""),
                epochs=row.get("epochs", ""),
                lr=row.get("lr", ""),
                val=_pct(float(row.get("val_accuracy") or 0.0)),
                test=test_text,
            )
        )
    return "\n".join(lines)


def render_evaluation_report(
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    path: str | Path,
    figures: Path | None = None,
) -> Path:
    """Write the evaluation report in Markdown.

    Args:
        metrics: Result of :func:`metrics_from_rows`.
        rows: Prediction rows used for the error analysis.
        config: Resolved configuration, used to describe the dataset.
        path: Destination Markdown file.
        figures: Folder holding the figures; defaults to ``reports/figures``.

    Returns:
        The written path.
    """
    figure_dir = figures or _figures_dir()
    class_names = list(metrics["classes"])
    errors = sorted(
        (row for row in rows if row["true_label"] != row["pred_label"]),
        key=lambda row: row["confidence"],
        reverse=True,
    )
    source = str(config["data"].get("source", "pets_mini"))
    if source == "synthetic":
        reproduction = [
            "python -m src.data --smoke",
            "python -m src.train --smoke",
            "python -m src.tune --smoke",
            "python -m src.evaluate --smoke",
            "python -m src.evaluate --report-only",
        ]
        full_note = (
            "For the full Oxford-IIIT Pet run, replace `--smoke` with "
            "`--config configs/smallcnn.yaml` or `--config configs/resnet18.yaml`."
        )
    else:
        reproduction = [
            "python -m src.data --config configs/smallcnn.yaml",
            "python -m src.train --config configs/smallcnn.yaml",
            "python -m src.tune --config configs/smallcnn.yaml",
            "python -m src.evaluate --config configs/smallcnn.yaml",
            "python -m src.evaluate --report-only",
        ]
        full_note = (
            "For the transfer-learning run, use `configs/resnet18.yaml` in the data, "
            "train, tune and evaluate commands."
        )
    lines = [
        "# Evaluation report — Pet Species Classifier",
        "",
        f"Generated: {metrics['generated_utc']} by `python -m src.evaluate --report-only`.",
        "",
        "## Summary",
        "",
        f"The model was evaluated once on the held-out **{metrics['n_test']}-image test split**.",
        f"Overall accuracy is **{_pct(metrics['accuracy'])}** with a 95% bootstrap confidence "
        f"interval of **{_interval(*metrics['accuracy_ci95'])}**.",
        f"Macro F1 is **{_pct(metrics['macro_f1'])}** "
        f"(95% CI {_interval(*metrics['macro_f1_ci95'])}); "
        f"weighted F1 is {_pct(metrics['weighted_f1'])} and log loss is "
        f"{metrics['log_loss']:.3f}.",
        "",
        "| Metric | Value | 95% CI |",
        "|---|---|---|",
        f"| Accuracy | {_pct(metrics['accuracy'])} | {_interval(*metrics['accuracy_ci95'])} |",
        f"| Macro F1 | {_pct(metrics['macro_f1'])} | {_interval(*metrics['macro_f1_ci95'])} |",
        f"| Weighted F1 | {_pct(metrics['weighted_f1'])} | not bootstrapped |",
        f"| Log loss | {metrics['log_loss']:.3f} | lower is better |",
        "",
        "The interval comes from resampling the test rows with replacement "
        f"({metrics['bootstrap']['n_resamples']} resamples, seed "
        f"{metrics['bootstrap']['seed']}). It describes uncertainty caused by this "
        "small test set; it does not cover a new camera, city or season.",
        "",
        "## Data and split",
        "",
        f"- Dataset source: `{source}` at `{config['data'].get('root')}`.",
        f"- Classes: {', '.join(class_names)}.",
        f"- Image size: {metrics.get('image_size') or config['data'].get('image_size')} pixels.",
        f"- Test images: {metrics['n_test']} (the test split was not used for training or tuning).",
        "- Split recipe: 70% train, 15% validation, 15% test, stratified by class.",
        "",
        "## Per-class metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for entry in metrics["per_class"]:
        lines.append(
            f"| {entry['class']} | {_pct(entry['precision'])} | {_pct(entry['recall'])} | "
            f"{_pct(entry['f1'])} | {entry['support']} |"
        )

    lines.extend(
        [
            "",
            "Read a row like this: recall for `cat` is the share of cat-labelled test "
            "images the model found; precision is the share of cat predictions that were "
            "really labelled cat.",
            "",
            "## Confusion matrix",
            "",
            "| True \\ Predicted | " + " | ".join(class_names) + " |",
            "|---|" + "---|" * len(class_names),
        ]
    )
    matrix = metrics["confusion_matrix"]
    for row_index, class_name in enumerate(class_names):
        cells = " | ".join(str(value) for value in matrix[row_index])
        lines.append(f"| {class_name} | {cells} |")
    mean_confidence_line = (
        f"Mean confidence on the predicted class is {_pct(metrics['mean_confidence'])}. "
    )
    if metrics["accuracy"] >= 0.999:
        mean_confidence_line += (
            "Because every prediction is correct, the probability assigned to the true "
            "class is the same number."
        )
    else:
        mean_confidence_line += (
            "The mean probability assigned to the true class is "
            f"{_pct(metrics['mean_confidence_true_class'])}."
        )
    lines.extend(
        [
            "",
            f"![Confusion matrix]({(figure_dir / 'confusion_matrix.png').relative_to(figure_dir.parent).as_posix()})",
            "",
            f"![Per-class metrics]({(figure_dir / 'per_class_metrics.png').relative_to(figure_dir.parent).as_posix()})",
            "",
            "## Confidence",
            "",
            mean_confidence_line,
            "",
            f"![Confidence histogram]({(figure_dir / 'confidence_histogram.png').relative_to(figure_dir.parent).as_posix()})",
            "",
            f"![Reliability diagram]({(figure_dir / 'calibration.png').relative_to(figure_dir.parent).as_posix()})",
            "",
            "## Error analysis",
            "",
        ]
    )
    if errors:
        lines.extend(
            [
                f"The model made **{len(errors)} error(s)** out of {metrics['n_test']} test images. "
                "Rows are sorted by confidence so the most confident mistakes appear first.",
                "",
                "| Image | True | Predicted | Confidence | Proposed fix |",
                "|---|---|---|---|---|",
            ]
        )
        for row in errors[:10]:
            lines.append(
                f"| `{row['image']}` | {row['true_label']} | {row['pred_label']} | "
                f"{_pct(row['confidence'])} | Add similar lighting/pose to training data; "
                "check the crop and label. |"
            )
        lines.extend(
            [
                "",
                "Review each row by opening the image and asking: is the label right, is the "
                "crop sensible, and would a person make the same mistake? Record the answer in "
                "the experiment log before changing the model.",
            ]
        )
    else:
        lines.extend(
            [
                "**No test images were misclassified in this run.** That is a property of this "
                "small fixture, not proof that the model is perfect. The synthetic classes differ "
                "mainly by colour and shape, so a high score mostly proves that the data pipeline, "
                "training loop and evaluation code agree. Use the Oxford-IIIT Pet images "
                "(`make data` without `--smoke`) for a meaningful error analysis.",
            ]
        )

    curves = figure_dir / "training_curves.png"
    lines.extend(["", "## Training curves", ""])
    if curves.exists():
        lines.extend(
            [
                f"![Training curves]({curves.relative_to(figure_dir.parent).as_posix()})",
                "",
                "The validation curve is the one that matters. A rising training curve with a "
                "flat or falling validation curve is overfitting.",
            ]
        )
    else:
        lines.append("_Training curves are written by `python -m src.train`._")

    if (figure_dir / "sample_predictions.png").exists():
        lines.extend(
            [
                "",
                "## Example predictions",
                "",
                f"![Sample predictions]({(figure_dir / 'sample_predictions.png').relative_to(figure_dir.parent).as_posix()})",
            ]
        )

    lines.extend(
        [
            "",
            "## Model comparison",
            "",
            _experiment_table(read_experiment_log(project_path("reports", "experiment_log.csv"))),
            "",
            "The comparison uses validation accuracy for model selection. The test column is "
            "filled only after the final model is chosen, so tuning cannot leak the test labels.",
            "",
            "## Reproduce this report",
            "",
            "```bash",
            *reproduction,
            "```",
            "",
            full_note,
            "",
            "## Caveats",
            "",
            "- A single test pass is reported; the test set was not reused for tuning.",
            "- The bootstrap interval covers sampling noise only, not dataset shift.",
            "- See `../docs/LIMITATIONS.md` and `model_card.md` for the specific limits.",
            "",
        ]
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def render_model_card(
    metrics: dict[str, Any],
    config: dict[str, Any],
    path: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a responsible-AI model card with measured numbers and limits.

    Args:
        metrics: Result of :func:`metrics_from_rows`.
        config: Resolved configuration.
        path: Destination Markdown file.
        meta: Model metadata from ``model_meta.json``.

    Returns:
        The written path.
    """
    meta = meta or {}
    source = str(config["data"].get("source", "pets_mini"))
    synthetic = source == "synthetic"
    class_text = ", ".join(metrics["classes"])
    per_class_lines = [
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for entry in metrics["per_class"]:
        per_class_lines.append(
            f"| {entry['class']} | {_pct(entry['precision'])} | {_pct(entry['recall'])} | "
            f"{_pct(entry['f1'])} | {entry['support']} |"
        )

    if synthetic:
        data_section = (
            "Training and evaluation used the **synthetic smoke fixture** generated by "
            "`labkit.make_synthetic_imagefolder`: coloured backgrounds with a bright shape per "
            "class. It exists to prove that every command works on a CPU in minutes. It is not a "
            "sample of photographs and must never be described as pet-image performance."
        )
        limitation_rows = [
            f"The committed numbers come from {metrics['n_test']} synthetic test images, not real "
            "photographs. The confidence interval therefore measures only the tiny fixture.",
            "Synthetic classes differ mainly in colour and shape. A model can reach a high score "
            "by learning colour, which will not transfer reliably to real cats and dogs.",
            "No breed, age, lighting, camera or background slices exist in the smoke data, so "
            "group fairness cannot be measured from this run.",
            "Dark, blurry, rotated, heavily occluded or non-photographic inputs are untested.",
            "The model has two outputs (cat, dog). It cannot say 'not a pet' and will force any "
            "image into one of the two classes.",
        ]
    else:
        data_section = (
            "Training used the Oxford-IIIT Pet mini dataset (cat and dog images, 200 per class by "
            "default), downloaded into `data/pets_mini` and split 70/15/15 by a fixed seed. The "
            "test split was held out until the final evaluation."
        )
        limitation_rows = [
            f"Accuracy is {_pct(metrics['accuracy'])} on the {metrics['n_test']}-image test "
            f"split; the 95% interval is {_interval(*metrics['accuracy_ci95'])}, so a different "
            "sample could move the result.",
            "Only cats and dogs are supported. Breeds, wildlife, drawings and screenshots are "
            "outside the training distribution.",
            "Low light, motion blur, extreme rotation and heavy occlusion are under-represented. "
            "Expect lower accuracy on phone photos taken at night.",
            "The model can use background and fur colour as shortcuts. A cat on a sofa and a dog "
            "on the same sofa may be confused when colour cues disagree with shape.",
            "No breed, age, camera or location metadata is stored, so subgroup fairness is not "
            "measured. Collect slice labels before claiming fairness.",
        ]

    lines = [
        "# Model card — Pet Species Classifier",
        "",
        f"Version: {meta.get('created_utc', metrics.get('model_version') or 'unknown')}  ",
        f"Checkpoint SHA-256: `{metrics.get('checkpoint_sha256') or 'not recorded'}`  ",
        "Licence: MIT (code); dataset keeps its own licence.",
        "",
        "## Model details",
        "",
        f"- Task: binary image classification ({class_text}).",
        f"- Architecture: `{metrics.get('model_name')}` "
        f"({meta.get('parameter_count', 'unknown')} parameters in the saved run).",
        f"- Input: RGB image resized to {metrics.get('image_size')} x {metrics.get('image_size')} "
        "pixels, ImageNet mean/std normalisation.",
        "- Output: one probability per class; the API returns the highest-scoring label.",
        "- Training: cross-entropy loss, AdamW, cosine learning-rate schedule, mixed precision on "
        "CUDA, batch-size back-off on out-of-memory.",
        "",
        "## Intended use",
        "",
        "- Teaching and demonstration of a complete image-classification pipeline.",
        "- A first-pass suggestion in a low-stakes pet photo organiser, always with a human able "
        "to correct the label.",
        "- Comparing baselines, transfer learning and evaluation methods in the course.",
        "",
        "## Out-of-scope use",
        "",
        "- Identifying a lost pet, matching a microchip or confirming ownership.",
        "- Veterinary triage, disease detection or any health decision.",
        "- Wildlife monitoring, biosecurity or legal evidence.",
        "- Any decision about a person, or any use where an error causes harm.",
        "- Inputs that are not cats or dogs; the model has no reject class.",
        "",
        "## Training data",
        "",
        data_section,
        "",
        "## Evaluation data",
        "",
        f"- Held-out test split with {metrics['n_test']} images.",
        f"- Classes: {class_text}; image size {metrics.get('image_size')} pixels.",
        "- Preprocessing in evaluation is the same code used by the API (`src.data.build_transforms`).",
        "",
        "## Performance",
        "",
        f"- Accuracy: **{_pct(metrics['accuracy'])}** "
        f"(95% CI {_interval(*metrics['accuracy_ci95'])}).",
        f"- Macro F1: **{_pct(metrics['macro_f1'])}** "
        f"(95% CI {_interval(*metrics['macro_f1_ci95'])}).",
        f"- Log loss: {metrics['log_loss']:.3f}.",
        "",
        *per_class_lines,
        "",
        "## Limitations",
        "",
    ]
    lines.extend(f"- {item}" for item in limitation_rows)
    lines.extend(
        [
            "",
            "## Ethical considerations",
            "",
            "- **Privacy:** images of pets can reveal homes, people and locations. Strip EXIF/GPS "
            "metadata before upload and do not store raw images longer than needed.",
            "- **Bias:** the dataset is not a random sample of all cats and dogs. Breed, colour, "
            "lighting and camera differences can create systematic errors.",
            "- **Overclaiming:** a high score on a small fixture is not evidence of field "
            "performance. Report the sample size and interval with every number.",
            "- **Animal welfare:** the model must not be used to make health or safety decisions.",
            "",
            "## Human oversight",
            "",
            "- Treat every prediction as a suggestion. A person confirms the label before it is "
            "used.",
            "- Reject or escalate when the top probability is below 0.60. The API returns all "
            "probabilities so a caller can apply this rule.",
            "- Keep an audit trail of model version, checkpoint hash and evaluation date.",
            "",
            "## Maintenance",
            "",
            "- Re-run the evaluation when the camera, location or pet population changes.",
            "- Monitor the share of low-confidence predictions and the share of rejected uploads.",
            "- Retrain when a slice (for example night photos) drops by more than five points "
            "against the validation baseline.",
            "- Re-run `python scripts/verify_submission.py reference_project` from the module "
            "folder before publishing a new version.",
            "",
        ]
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def regenerate_reports(
    config: dict[str, Any],
    predictions_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> dict[str, Any]:
    """Rebuild metrics, figures, report and model card from saved predictions.

    Args:
        config: Resolved configuration.
        predictions_path: CSV of predictions; defaults to ``reports/predictions.csv``.
        meta_path: Model metadata file; defaults to ``models/model_meta.json``.

    Returns:
        The recomputed metrics dictionary.
    """
    predictions_file = (
        Path(predictions_path) if predictions_path else project_path("reports", "predictions.csv")
    )
    meta_file = Path(meta_path) if meta_path else project_path("models", "model_meta.json")
    rows = load_predictions(predictions_file)
    meta = read_json(meta_file) if meta_file.exists() else {}
    classes = list(meta.get("classes") or config["data"].get("classes") or ["cat", "dog"])
    metrics = metrics_from_rows(
        rows,
        classes,
        meta=meta,
        dataset_label=str(config["data"].get("source", "unknown")),
    )

    reports = project_path("reports")
    figures = _figures_dir()
    write_json(reports / "metrics.json", metrics)
    plot_confusion(metrics["confusion_matrix"], classes, figures / "confusion_matrix.png")
    plot_per_class(metrics["per_class"], figures / "per_class_metrics.png")
    plot_confidences(rows, figures / "confidence_histogram.png")
    plot_calibration(rows, figures / "calibration.png")
    data_root = project_path(str(config["data"]["root"]))
    sample_path = figures / "sample_predictions.png"
    try:
        if plot_samples(rows, data_root, sample_path) is None and sample_path.exists():
            sample_path.unlink()
    except OSError as exc:  # pragma: no cover - only when local images were deleted
        LOGGER.warning("Could not draw sample predictions: %s", exc)
    render_evaluation_report(metrics, rows, config, reports / "evaluation_report.md", figures)
    render_model_card(metrics, config, reports / "model_card.md", meta)
    LOGGER.info("Regenerated evaluation report and model card from %s", predictions_file)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for ``python -m src.evaluate``."""
    parser = argparse.ArgumentParser(
        description="Evaluate the saved checkpoint and build the reports."
    )
    parser.add_argument(
        "--config",
        default=None,
        help=(
            "YAML configuration file. Normal evaluation defaults to configs/smallcnn.yaml; "
            "--report-only reuses reports/evaluation_config.json when this is omitted."
        ),
    )
    parser.add_argument("--smoke", action="store_true", help="Use the synthetic smoke settings.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild reports and figures from reports/predictions.csv without the model.",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default=None, help="Override device: cpu, cuda or mps.")
    parser.add_argument("--predictions", default=None, help="Alternative prediction CSV.")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Evaluate the model or regenerate the documentation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    reports = project_path("reports")
    if args.report_only:
        if args.config:
            config = load_config(args.config)
        else:
            saved_config = reports / "evaluation_config.json"
            config = (
                read_json(saved_config)
                if saved_config.exists()
                else load_config("configs/smoke.yaml")
            )
        if args.smoke:
            config = apply_smoke_overrides(config)
    else:
        config = load_config(args.config or "configs/smallcnn.yaml")
        if args.smoke:
            config = apply_smoke_overrides(config)

    predictions_path = Path(args.predictions) if args.predictions else reports / "predictions.csv"
    clock = Timer()
    with clock:
        if args.report_only:
            metrics = regenerate_reports(config, predictions_path=predictions_path)
        else:
            device = labkit.get_device(args.device)
            model, meta = load_model(device=device)
            rows = predict_split(
                model,
                config,
                split=args.split,
                device=device,
                expected_classes=list(meta["classes"]),
            )
            save_predictions(rows, predictions_path)
            metrics = metrics_from_rows(
                rows,
                list(meta["classes"]),
                meta=meta,
                dataset_label=str(config["data"].get("source", "unknown")),
            )
            write_json(reports / "metrics.json", metrics)
            write_json(reports / "evaluation_config.json", config)
            figures = _figures_dir()
            plot_confusion(
                metrics["confusion_matrix"], list(meta["classes"]), figures / "confusion_matrix.png"
            )
            plot_per_class(metrics["per_class"], figures / "per_class_metrics.png")
            plot_confidences(rows, figures / "confidence_histogram.png")
            plot_calibration(rows, figures / "calibration.png")
            plot_samples(
                rows, project_path(str(config["data"]["root"])), figures / "sample_predictions.png"
            )
            _update_test_accuracy(meta, metrics)
            render_evaluation_report(
                metrics, rows, config, reports / "evaluation_report.md", figures
            )
            render_model_card(metrics, config, reports / "model_card.md", meta)

    print(f"Test images : {metrics['n_test']}")
    print(
        f"Accuracy    : {_pct(metrics['accuracy'])} (95% CI {_interval(*metrics['accuracy_ci95'])})"
    )
    print(f"Macro F1    : {_pct(metrics['macro_f1'])}")
    print(f"Report      : {reports / 'evaluation_report.md'}")
    print(f"Model card  : {reports / 'model_card.md'}")
    print(f"Seconds     : {clock.elapsed():.1f}")
    return metrics


def _update_test_accuracy(meta: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Copy the final test accuracy into the matching experiment-log row."""
    log_path = project_path("reports", "experiment_log.csv")
    run_name = str(meta.get("run_name") or "")
    rows = read_experiment_log(log_path)
    for row in rows:
        if row.get("run") == run_name:
            row["test_accuracy"] = str(metrics["accuracy"])
            update_experiment_log(log_path, row)
            return


if __name__ == "__main__":
    main()
