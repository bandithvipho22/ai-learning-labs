"""Train SmallCNN or ResNet-18 and save everything a run needs.

One command trains, validates each epoch, keeps the best checkpoint and writes
``outputs/<run>/run_summary.json``. Mixed precision is enabled automatically on
CUDA, and the first batch probes the GPU so an out-of-memory error halves the
batch instead of stopping the run.

Examples::

    python -m src.train --smoke
    python -m src.train --config configs/smallcnn.yaml
    python -m src.train --config configs/resnet18.yaml
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import labkit
import matplotlib.pyplot as plt
import torch
from labkit.plotting import save_figure, set_style
from torch import nn
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from src import data as data_module
from src.models import build_model
from src.utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    Timer,
    apply_smoke_overrides,
    count_parameters,
    ensure_dir,
    format_seconds,
    load_config,
    project_path,
    save_checkpoint,
    seed_everything,
    update_experiment_log,
    utc_now,
    write_json,
)

LOGGER = logging.getLogger(__name__)


def _autocast(device: torch.device) -> Any:
    """Return the hardware-checked autocast context (BF16 on Ada/Ampere, FP16 on older CUDA)."""
    return labkit.resolve_precision("auto", device).autocast()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    accumulation_steps: int = 1,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Train for one epoch and return mean loss and accuracy.

    Args:
        model: Model to train.
        loader: Training DataLoader.
        criterion: Loss function, usually cross-entropy.
        optimizer: Optimiser.
        scaler: Gradient scaler for mixed precision.
        device: Compute device.
        accumulation_steps: Micro-batches per optimiser update.
        max_batches: Optional cap, used by tests and quick experiments.

    Returns:
        Dictionary with ``loss``, ``accuracy`` and ``samples``.
    """
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be at least 1")
    model.train()
    running_loss = 0.0
    correct = 0
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    limit = len(loader) if max_batches is None else min(len(loader), max_batches)

    for step, (images, labels) in enumerate(loader):
        if step >= limit:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss / accumulation_steps).backward()
        if (step + 1) % accumulation_steps == 0 or step + 1 == limit:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch = labels.size(0)
        running_loss += float(loss.detach()) * batch
        correct += int((logits.argmax(dim=1) == labels).sum())
        seen += batch

    if seen == 0:
        return {"loss": 0.0, "accuracy": 0.0, "samples": 0}
    return {"loss": running_loss / seen, "accuracy": correct / seen, "samples": float(seen)}


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a model on a loader without changing any weights.

    Args:
        model: Model in evaluation mode.
        loader: Validation or test DataLoader.
        criterion: Loss function.
        device: Compute device.

    Returns:
        Dictionary with ``loss``, ``accuracy`` and ``samples``.
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    seen = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device):
            logits = model(images)
            loss = criterion(logits, labels)
        batch = labels.size(0)
        running_loss += float(loss.detach()) * batch
        correct += int((logits.argmax(dim=1) == labels).sum())
        seen += batch
    if seen == 0:
        return {"loss": 0.0, "accuracy": 0.0, "samples": 0}
    return {"loss": running_loss / seen, "accuracy": correct / seen, "samples": float(seen)}


def _probe_batch_size(
    model: nn.Module,
    dataset: Dataset,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    requested: int,
) -> int:
    """Find a batch size that fits by trying one real training step.

    On CPU the requested size is returned unchanged. On CUDA
    :func:`labkit.auto_batch_size` halves the size after every out-of-memory
    error. The probe itself is a genuine optimisation step, which is why the
    probe runs before the epoch loop and is logged.

    Args:
        model: Model being trained.
        dataset: Training dataset.
        criterion: Loss function.
        optimizer: Optimiser.
        scaler: Gradient scaler.
        device: Compute device.
        requested: Batch size from the configuration.

    Returns:
        A batch size that fits in memory (at least one image).
    """
    if device.type != "cuda":
        return requested

    count = min(len(dataset), requested)
    if count < 1:
        return 1
    tensors = [dataset[index] for index in range(count)]
    images = torch.stack([item[0] for item in tensors])
    labels_all = torch.tensor([int(item[1]) for item in tensors], dtype=torch.long)

    def trial(batch_size: int) -> bool:
        x = images[:batch_size].to(device)
        y = labels_all[:batch_size].to(device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        return True

    resolved, result = labkit.auto_batch_size(trial, start=count, min_batch=min(4, count))
    if result is None:
        resolved = min(4, count)
    LOGGER.info("Batch-size probe: requested %d, using %d", requested, resolved)
    return resolved


def _plot_history(history: list[dict[str, float]], path: Path) -> Path:
    """Draw loss and accuracy curves for one training run."""
    set_style()
    epochs = [entry["epoch"] for entry in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(epochs, [entry["train_loss"] for entry in history], marker="o", label="train")
    axes[0].plot(epochs, [entry["val_loss"] for entry in history], marker="o", label="validation")
    axes[0].set_title("Cross-entropy loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [entry["train_accuracy"] for entry in history], marker="o", label="train")
    axes[1].plot(
        epochs, [entry["val_accuracy"] for entry in history], marker="o", label="validation"
    )
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend()
    return save_figure(fig, path)


def run_training(
    config: dict[str, Any],
    device: torch.device | None = None,
    save_model: bool = True,
    notes: str = "training run",
) -> dict[str, Any]:
    """Run a full training job from a resolved configuration.

    Args:
        config: Configuration with ``data``, ``model`` and ``train`` sections.
        device: Optional device override.
        save_model: Copy the best checkpoint to ``models/`` and write
            ``model_meta.json``. Tuning trials pass ``False``.
        notes: Short text stored in the experiment log.

    Returns:
        Result dictionary with ``run_dir``, ``metrics``, ``seconds``,
        ``batch_size``, ``peak_memory_gb`` and ``history``.
    """
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = device or labkit.get_device()
    data_cfg = config["data"]
    model_cfg = config.get("model", {})
    train_cfg = config.get("train", {})

    image_size = int(data_cfg.get("image_size", 224))
    requested_batch = int(train_cfg.get("batch_size", 32))
    epochs = int(train_cfg.get("epochs", 10))
    if epochs < 1:
        raise ValueError("train.epochs must be at least 1")
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    num_workers = int(train_cfg.get("num_workers", 0))
    run_dir = ensure_dir(project_path(str(train_cfg.get("output_dir", "outputs/run"))))
    run_name = str(config.get("run_name") or run_dir.name)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    LOGGER.info(
        "Training %s on %s | image %d | batch %d | epochs %d",
        model_cfg.get("name", "smallcnn"),
        device,
        image_size,
        requested_batch,
        epochs,
    )

    data_module.ensure_dataset(config)
    built, classes = data_module.make_datasets(config)
    if len(classes) < 2:
        raise ValueError("Training needs at least two classes")

    model = build_model(
        name=str(model_cfg.get("name", "smallcnn")),
        num_classes=len(classes),
        pretrained=bool(model_cfg.get("pretrained", False)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", True)),
        dropout=float(model_cfg.get("dropout", 0.3)),
    ).to(device)
    parameters = count_parameters(model, trainable_only=False)
    LOGGER.info(
        "Model parameters: %s (%s trainable)", f"{parameters:,}", f"{count_parameters(model):,}"
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = labkit.resolve_precision("auto", device).grad_scaler()

    batch_size = _probe_batch_size(
        model, built["train"], criterion, optimizer, scaler, device, requested_batch
    )
    accumulation = labkit.gradient_accumulation_steps(requested_batch, batch_size)
    loaders = data_module.make_loaders(
        built, batch_size=batch_size, num_workers=num_workers, seed=seed
    )
    if accumulation > 1:
        LOGGER.info(
            "Batch reduced to %d; accumulating %d steps for an effective batch of %d",
            batch_size,
            accumulation,
            requested_batch,
        )

    history: list[dict[str, float]] = []
    best_score = (-1.0, float("-inf"))
    best_accuracy = -1.0
    best_epoch = 0
    best_loss = 0.0
    clock = Timer()
    clock.__enter__()
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_metrics = train_one_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            scaler,
            device,
            accumulation_steps=accumulation,
        )
        val_metrics = evaluate_loader(model, loaders["val"], criterion, device)
        scheduler.step()
        entry = {
            "epoch": float(epoch),
            "train_loss": float(train_metrics["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "val_loss": float(val_metrics["loss"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": time.perf_counter() - started,
        }
        history.append(entry)
        LOGGER.info(
            "Epoch %d/%d | train loss %.4f acc %.3f | val loss %.4f acc %.3f",
            epoch,
            epochs,
            entry["train_loss"],
            entry["train_accuracy"],
            entry["val_loss"],
            entry["val_accuracy"],
        )

        score = (entry["val_accuracy"], -entry["val_loss"])
        if score > best_score:
            best_score = score
            best_accuracy = entry["val_accuracy"]
            best_epoch = epoch
            best_loss = entry["val_loss"]
            save_checkpoint(
                run_dir / "best.pt",
                model,
                classes=classes,
                model_name=str(model_cfg.get("name", "smallcnn")),
                image_size=image_size,
                epoch=epoch,
                val_accuracy=best_accuracy,
            )
    clock.__exit__()
    seconds = clock.elapsed()
    plot_path = _plot_history(history, run_dir / "training_curves.png")
    write_json(run_dir / "history.json", history)

    if not (run_dir / "best.pt").exists():  # defensive: zero-epoch configuration
        save_checkpoint(
            run_dir / "best.pt",
            model,
            classes=classes,
            model_name=str(model_cfg.get("name", "smallcnn")),
            image_size=image_size,
            epoch=epochs,
            val_accuracy=best_accuracy,
        )

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    peak_memory = labkit.peak_memory_gb()
    metrics = {
        "best_val_accuracy": best_accuracy,
        "best_val_loss": best_loss,
        "best_epoch": best_epoch,
        "final_train_accuracy": history[-1]["train_accuracy"] if history else 0.0,
        "parameter_count": parameters,
        "classes": classes,
    }
    labkit.write_run_summary(
        run_dir,
        device=str(device),
        gpu_name=gpu_name,
        peak_memory_gb=peak_memory,
        batch_size=batch_size,
        image_size=image_size,
        epochs=epochs,
        seconds=seconds,
        metrics=metrics,
        config=config,
        extra={
            "run_name": run_name,
            "requested_batch_size": requested_batch,
            "gradient_accumulation_steps": accumulation,
            "trainable_parameters": count_parameters(model),
        },
    )

    if save_model:
        models_dir = ensure_dir(project_path("models"))
        checkpoint_path = models_dir / "best.pt"
        shutil.copy2(run_dir / "best.pt", checkpoint_path)
        reports_figures = ensure_dir(project_path("reports", "figures"))
        shutil.copy2(plot_path, reports_figures / "training_curves.png")

        meta = {
            "model_name": str(model_cfg.get("name", "smallcnn")),
            "classes": classes,
            "image_size": image_size,
            "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            "dataset": str(data_cfg.get("source", "pets_mini")),
            "dataset_root": str(data_cfg.get("root")),
            "run_name": run_name,
            "created_utc": utc_now(),
            "checkpoint": "models/best.pt",
            "checkpoint_sha256": labkit.sha256_file(checkpoint_path),
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "requested_batch_size": requested_batch,
            "parameter_count": parameters,
            "metrics": {
                "val_accuracy": best_accuracy,
                "val_loss": best_loss,
                "best_epoch": best_epoch,
            },
            "notes": (
                "Synthetic smoke fixture. Metrics describe separable generated shapes, "
                "not real photographs."
                if data_cfg.get("source") == "synthetic"
                else "Trained on the Oxford-IIIT Pet mini dataset."
            ),
        }
        write_json(models_dir / "model_meta.json", meta)
        LOGGER.info("Wrote model metadata to %s", models_dir / "model_meta.json")

    update_experiment_log(
        project_path("reports", "experiment_log.csv"),
        {
            "run": run_name,
            "timestamp_utc": utc_now(),
            "model": str(model_cfg.get("name", "smallcnn")),
            "dataset": str(data_cfg.get("source", "pets_mini")),
            "image_size": image_size,
            "batch_size": batch_size,
            "epochs": epochs,
            "lr": lr,
            "val_accuracy": best_accuracy,
            "val_loss": best_loss,
            "seconds": seconds,
            "notes": notes,
        },
    )
    LOGGER.info("Training finished in %s", format_seconds(seconds))
    return {
        "run_dir": str(run_dir),
        "run_name": run_name,
        "metrics": metrics,
        "seconds": seconds,
        "batch_size": batch_size,
        "accumulation_steps": accumulation,
        "peak_memory_gb": peak_memory,
        "history": history,
        "classes": classes,
        "device": str(device),
    }


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for ``python -m src.train``."""
    parser = argparse.ArgumentParser(description="Train the pet species classifier.")
    parser.add_argument(
        "--config", default="configs/smallcnn.yaml", help="YAML configuration file."
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Tiny synthetic CPU run, no downloads."
    )
    parser.add_argument("--device", default=None, help="Override device: cpu, cuda or mps.")
    parser.add_argument(
        "--simulate-8gb",
        action="store_true",
        help="Cap CUDA memory as if the card had 8 GB.",
    )
    parser.add_argument(
        "--no-pretrained", action="store_true", help="Do not load ImageNet weights."
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override the epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the batch size.")
    parser.add_argument("--image-size", type=int, default=None, help="Override the input size.")
    parser.add_argument("--model", default=None, help="Override the model: smallcnn or resnet18.")
    parser.add_argument("--output-dir", default=None, help="Override the run output folder.")
    parser.add_argument(
        "--run-name", default=None, help="Name used in logs and the experiment table."
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Train from the command line and print the result summary."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides.setdefault("train", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides.setdefault("train", {})["batch_size"] = args.batch_size
    if args.image_size is not None:
        overrides.setdefault("data", {})["image_size"] = args.image_size
    if args.model is not None:
        overrides.setdefault("model", {})["name"] = args.model
    if args.no_pretrained:
        overrides.setdefault("model", {})["pretrained"] = False
    if args.output_dir is not None:
        overrides.setdefault("train", {})["output_dir"] = args.output_dir
    if args.run_name is not None:
        overrides["run_name"] = args.run_name
    if overrides:
        from src.utils import deep_merge

        config = deep_merge(config, overrides)

    if args.simulate_8gb:
        labkit.simulate_memory_limit(8.0)
    device = labkit.get_device(args.device)
    result = run_training(config, device=device)
    print(f"Run folder : {result['run_dir']}")
    print(f"Device     : {result['device']}")
    print(f"Batch size : {result['batch_size']} (x{result['accumulation_steps']} accumulation)")
    print(f"Best val   : {result['metrics']['best_val_accuracy']:.3f}")
    print(f"Seconds    : {result['seconds']:.1f}")
    return result


if __name__ == "__main__":
    main()
