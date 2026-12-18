"""Reusable classifier training and export for the Module 9 serving API."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from labkit import (
    auto_batch_size,
    describe_hardware,
    get_device,
    make_synthetic_imagefolder,
    peak_memory_gb,
    reset_peak_memory,
    resolve_precision,
    set_seed,
    simulate_memory_limit,
    write_run_summary,
)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2

from serving.loading import build_model, default_meta, save_model
from serving.preprocessing import build_eval_transform

logger = logging.getLogger("serving.train")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_train_transform(image_size: int) -> Any:
    """Light augmentation used only on the training split."""
    return v2.Compose(
        [
            v2.ToImage(),
            v2.RandomResizedCrop(image_size, scale=(0.7, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(MEAN), std=list(STD)),
        ]
    )


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    precision: Any | None = None,
    limit_batches: int | None = None,
) -> tuple[float, float]:
    """Train or evaluate for one pass over ``loader``."""
    precision = precision or resolve_precision("auto", device)
    training = optimizer is not None
    non_blocking = device.type == "cuda"
    model.train(training)
    total_loss = 0.0
    correct = 0
    seen = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (images, labels) in enumerate(loader):
            if limit_batches is not None and batch_index >= limit_batches:
                break
            images = images.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            if training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                assert optimizer is not None
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += float(loss.detach()) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum())
            seen += labels.size(0)
    if seen == 0:
        return float("nan"), float("nan")
    return total_loss / seen, correct / seen


def train_and_export(
    *,
    data_dir: Path,
    out_dir: Path,
    download_root: Path,
    smoke: bool = False,
    download: bool = False,
    per_class: int = 200,
    architecture: str = "small_cnn",
    image_size: int = 160,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 42,
    device_name: str | None = None,
    simulate_8gb: bool = False,
    version: str = "1.0.0",
    limit_batches: int | None = None,
) -> dict[str, Any]:
    """Train the serving classifier and write checkpoint, metadata and summary."""
    started = time.perf_counter()
    set_seed(seed)

    if smoke:
        make_synthetic_imagefolder(
            data_dir, classes=("cat", "dog"), per_class=20, size=64, seed=seed
        )
    elif not (data_dir / "train").is_dir():
        if download:
            from labkit import prepare_pets_mini

            prepare_pets_mini(
                dest=data_dir,
                download_root=download_root,
                per_class=per_class,
                download=True,
                seed=seed,
            )
        else:
            raise FileNotFoundError(
                f"Dataset not found: {data_dir / 'train'}. "
                "Run with --download (needs internet) or pass --data."
            )

    device = get_device(device_name)
    if simulate_8gb:
        simulate_memory_limit(8.0)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        reset_peak_memory()

    train_dataset = ImageFolder(data_dir / "train", transform=build_train_transform(image_size))
    eval_transform = build_eval_transform(image_size, list(MEAN), list(STD))
    val_dataset = ImageFolder(data_dir / "val", transform=eval_transform)
    test_dir = data_dir / "test"
    test_dataset = (
        ImageFolder(test_dir, transform=eval_transform) if test_dir.is_dir() else val_dataset
    )
    if val_dataset.classes != train_dataset.classes:
        raise ValueError("train and val folders have different class names")
    classes = list(train_dataset.classes)

    model = build_model(architecture, len(classes)).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    precision = resolve_precision("auto", device)
    scaler = precision.grad_scaler()

    if device.type == "cuda":

        def probe(size: int) -> float:
            images = torch.randn(size, 3, image_size, image_size, device=device)
            labels = torch.randint(0, len(classes), (size,), device=device)
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            optimizer.zero_grad(set_to_none=True)
            return float(loss.detach())

        chosen, _ = auto_batch_size(probe, start=batch_size, min_batch=1)
        batch_size = chosen

    generator = torch.Generator().manual_seed(seed)
    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_pin,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_pin
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=use_pin
    )

    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_val_accuracy = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scaler,
            precision=precision,
            limit_batches=limit_batches,
        )
        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            None,
            scaler,
            precision=precision,
            limit_batches=limit_batches,
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_accuracy, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_accuracy, 4),
            }
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_loss, test_accuracy = run_epoch(
        model,
        test_loader,
        criterion,
        device,
        None,
        scaler,
        precision=precision,
        limit_batches=limit_batches,
    )
    seconds = time.perf_counter() - started
    hardware = describe_hardware()

    metrics = {
        "best_val_accuracy": round(float(best_val_accuracy), 4),
        "test_accuracy": round(float(test_accuracy), 4),
        "test_loss": round(float(test_loss), 4),
        "n_train": len(train_dataset),
        "n_val": len(val_dataset),
        "n_test": len(test_dataset),
    }
    meta = default_meta(
        classes=classes,
        image_size=image_size,
        architecture=architecture,
        version=version,
        mean=MEAN,
        std=STD,
        model_name="Pet species classifier" if not smoke else "Smoke test classifier",
    )
    meta.update(
        {
            "metrics": metrics,
            "seed": seed,
            "training_date": time.strftime("%Y-%m-%d", time.gmtime()),
            "dataset": {
                "root": str(data_dir),
                "classes": classes,
                "n_train": len(train_dataset),
                "n_val": len(val_dataset),
                "n_test": len(test_dataset),
                "source": "synthetic" if smoke else "ImageFolder",
            },
            "training": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "device": str(device),
                "precision": precision.name,
                "history": history,
            },
            "preprocessing": {
                "resize": [image_size, image_size],
                "color": "RGB",
                "scale": "[0, 1]",
                "normalize": {"mean": list(MEAN), "std": list(STD)},
            },
        }
    )
    paths = save_model(model, out_dir, meta)
    summary_path = write_run_summary(
        out_dir,
        device=str(device),
        gpu_name=hardware.get("gpu_name"),
        peak_memory_gb=peak_memory_gb(),
        batch_size=batch_size,
        image_size=image_size,
        epochs=epochs,
        seconds=round(seconds, 2),
        metrics=metrics,
        config={
            "architecture": architecture,
            "learning_rate": learning_rate,
            "seed": seed,
            "smoke": smoke,
            "precision": precision.name,
            "data": str(data_dir),
        },
        extra={"history": history, "checkpoint": str(paths["checkpoint"])},
    )
    return {
        "classes": classes,
        "metrics": metrics,
        "seconds": seconds,
        "checkpoint": paths["checkpoint"],
        "meta": paths["meta"],
        "summary": summary_path,
    }
