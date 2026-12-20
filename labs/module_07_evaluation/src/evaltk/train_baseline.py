"""Baseline trainer and synthetic prediction smoke exporter for Module 7."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from labkit import (
    auto_batch_size,
    get_device,
    peak_memory_gb,
    set_seed,
    simulate_memory_limit,
    write_run_summary,
)

from evaltk.predictions import make_synthetic_predictions, save_predictions

logger = logging.getLogger("evaltk.train_baseline")

MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = MODULE_ROOT / "outputs" / "resnet18"


class SmallCNN:
    """Lightweight convolutional baseline constructed with deferred torch import."""

    def __new__(cls, num_classes: int) -> Any:
        import torch.nn as nn

        class _SmallCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2),
                    nn.Conv2d(64, 128, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.AdaptiveAvgPool2d(1),
                )
                self.classifier = nn.Sequential(
                    nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes)
                )

            def forward(self, inputs: Any) -> Any:
                return self.classifier(self.features(inputs))

        return _SmallCNN()


def nn_linear(in_features: int, out_features: int) -> Any:
    """Create a linear layer while keeping module level torch import optional."""
    import torch.nn as nn

    return nn.Linear(in_features, out_features)


def _build_model(architecture: str, num_classes: int, pretrained: bool) -> Any:
    if architecture == "smallcnn":
        return SmallCNN(num_classes)
    from torchvision import models

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.fc = nn_linear(model.fc.in_features, num_classes)
    return model


def _loaders(data: Path, image_size: int, batch_size: int) -> tuple[Any, Any, Any]:
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tf = transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor(), normalize]
    )
    return (
        DataLoader(
            datasets.ImageFolder(data / "train", transform=tf),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
        ),
        DataLoader(
            datasets.ImageFolder(data / "val", transform=tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        ),
        DataLoader(
            datasets.ImageFolder(data / "test", transform=tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        ),
    )


def _probe_batch(
    model: Any,
    dataset: Any,
    device: Any,
    batch_size: int,
    optimizer: Any,
    criterion: Any,
    precision: Any,
) -> float:
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    images, targets = next(iter(loader))
    images, targets = images.to(device), targets.to(device)
    optimizer.zero_grad(set_to_none=True)
    with precision.autocast():
        loss = criterion(model(images), targets)
    loss.backward()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def _train_epoch(
    model: Any,
    loader: Any,
    device: Any,
    optimizer: Any,
    criterion: Any,
    scaler: Any,
    precision: Any,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with precision.autocast():
            loss = criterion(model(images), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach()) * len(images)
        total_rows += len(images)
    return total_loss / max(total_rows, 1)


def _predict(model: Any, loader: Any, device: Any) -> tuple[np.ndarray, np.ndarray, float]:
    import torch

    model.eval()
    prob_batches, label_batches = [], []
    rows = 0
    started = time.perf_counter()
    with torch.no_grad():
        for images, targets in loader:
            logits = model(images.to(device))
            prob_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
            label_batches.append(targets.numpy())
            rows += len(targets)
    elapsed = time.perf_counter() - started
    return (
        np.concatenate(prob_batches, axis=0),
        np.concatenate(label_batches, axis=0),
        elapsed / max(rows, 1) * 1000.0,
    )


def _accuracy(labels: np.ndarray, probabilities: np.ndarray) -> float:
    return float(np.mean(np.argmax(probabilities, axis=1) == labels))


def _model_size_mb(model: Any) -> float:
    total = sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()])
    return round(total / (1024 * 1024), 3)


def _run_smoke(args: argparse.Namespace) -> int:
    out = args.out
    predictions = make_synthetic_predictions(n_per_class=40, classes=("cat", "dog"), seed=args.seed)
    path = save_predictions(
        out / "predictions.npz",
        y_true=predictions.y_true,
        y_pred=predictions.y_pred,
        probs=predictions.probs,
        classes=predictions.classes,
        files=predictions.files,
        meta=predictions.meta,
    )
    accuracy = float(np.mean(predictions.y_true == predictions.y_pred))
    write_run_summary(
        out,
        device="cpu",
        seconds=0.0,
        epochs=0,
        metrics={"test_accuracy": accuracy},
        config={"smoke": True, "seed": args.seed},
        extra={"predictions": str(path), "note": "Synthetic predictions; no model was trained."},
    )
    logger.info("Smoke predictions written to %s (accuracy %.3f)", path, accuracy)
    return 0


def _run_full(args: argparse.Namespace) -> int:
    import torch
    import torch.nn as nn
    from labkit import resolve_precision

    data = args.data
    if args.prepare:
        from labkit import prepare_pets_mini

        prepare_pets_mini(
            dest=data,
            download_root=data.parent,
            per_class=args.per_class,
            classes=("cat", "dog"),
            download=True,
            seed=args.seed,
        )
    for split in ("train", "val", "test"):
        if not (data / split).is_dir():
            logger.error("Missing %s; pass --prepare first.", data / split)
            return 2

    set_seed(args.seed)
    device = get_device()
    started = time.perf_counter()

    scratch_train, _, _ = _loaders(data, args.image_size, args.batch_size)
    classes = list(scratch_train.dataset.classes)
    model = _build_model(args.arch, len(classes), args.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    precision = resolve_precision("auto", device)
    scaler = precision.grad_scaler()

    batch_size, result = auto_batch_size(
        lambda size: _probe_batch(
            model, scratch_train.dataset, device, size, optimizer, criterion, precision
        ),
        start=args.batch_size,
    )
    if result is None:
        logger.error("Could not run even batch size 1; check memory.")
        return 2

    train_loader, val_loader, test_loader = _loaders(data, args.image_size, batch_size)
    for epoch in range(1, args.epochs + 1):
        loss = _train_epoch(model, train_loader, device, optimizer, criterion, scaler, precision)
        val_probs, val_labels, _ = _predict(model, val_loader, device)
        logger.info(
            "Epoch %d/%d: loss %.4f, val_acc %.4f",
            epoch,
            args.epochs,
            loss,
            _accuracy(val_labels, val_probs),
        )

    probabilities, labels, milliseconds = _predict(model, test_loader, device)
    test_accuracy = _accuracy(labels, probabilities)
    predicted = np.argmax(probabilities, axis=1)
    files = [str(path) for path, _ in test_loader.dataset.samples]
    meta = {
        "model": f"{args.arch} baseline",
        "architecture": args.arch,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "ms_per_image": round(milliseconds, 3),
        "size_mb": _model_size_mb(model),
        "source": str(data),
        "epochs": args.epochs,
        "image_size": args.image_size,
        "seed": args.seed,
        "pretrained": bool(args.pretrained),
    }
    prediction_path = save_predictions(
        args.out / "predictions.npz",
        y_true=np.asarray([classes[i] for i in labels]),
        y_pred=np.asarray([classes[i] for i in predicted]),
        probs=probabilities,
        classes=classes,
        files=files,
        meta=meta,
    )
    seconds = round(time.perf_counter() - started, 2)
    write_run_summary(
        args.out,
        device=str(device),
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        peak_memory_gb=peak_memory_gb(),
        batch_size=batch_size,
        image_size=args.image_size,
        epochs=args.epochs,
        seconds=seconds,
        metrics={"test_accuracy": test_accuracy},
        config=vars(args),
        extra={"predictions": str(prediction_path), "classes": classes},
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for training or exporting smoke predictions."""
    parser = argparse.ArgumentParser(
        prog="python -m evaltk.train_baseline", description="Baseline trainer."
    )
    parser.add_argument("--data", type=Path, default=MODULE_ROOT / "data" / "pets_mini")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arch", choices=("smallcnn", "resnet18"), default="resnet18")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pretrained", action="store_true", help="Load ImageNet weights.")
    parser.add_argument("--prepare", action="store_true", help="Download and split mini pets.")
    parser.add_argument("--per-class", type=int, default=60, help="Images per class.")
    parser.add_argument("--smoke", action="store_true", help="Write synthetic predictions only.")
    parser.add_argument("--simulate-8gb", action="store_true", help="Cap CUDA memory to 8 GB.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run baseline training or synthetic smoke export."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if args.simulate_8gb:
        simulate_memory_limit(8.0)
    args.out.mkdir(parents=True, exist_ok=True)
    return _run_smoke(args) if args.smoke else _run_full(args)


if __name__ == "__main__":
    sys.exit(main())
