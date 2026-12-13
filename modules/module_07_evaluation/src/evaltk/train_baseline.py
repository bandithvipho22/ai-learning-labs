"""Train a small baseline and write ``predictions.npz`` for the report.

Two modes:

``--smoke``
    No dataset and no training. It writes deterministic synthetic predictions so
    you can check the evaluation pipeline in seconds.
Full mode
    Trains a SmallCNN or a ResNet-18 head on ``data/pets_mini`` (CPU or GPU),
    measures test accuracy, inference time and model size, then writes the
    prediction archive and ``run_summary.json``.

The full path is designed for one 8 GB GPU: mixed precision on CUDA, batch 32
with automatic out-of-memory back-off, image size 160 and ``num_workers=0`` on
Windows.
"""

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
    """Small convolutional baseline; defined without importing torch at module load."""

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


def _build_model(architecture: str, num_classes: int, pretrained: bool) -> Any:
    """Create the requested model with a fresh classifier head."""
    if architecture == "smallcnn":
        return SmallCNN(num_classes)

    from torchvision import models

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = True
    model.fc = nn_linear(model.fc.in_features, num_classes)
    return model


def nn_linear(in_features: int, out_features: int) -> Any:
    """Create a linear layer without importing torch at module import time."""
    import torch.nn as nn

    return nn.Linear(in_features, out_features)


def _loaders(data: Path, image_size: int, batch_size: int) -> tuple[Any, Any, Any]:
    """Build train, validation and test loaders with safe Windows defaults."""
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose(
        [transforms.Resize((image_size, image_size)), transforms.ToTensor(), normalize]
    )
    train_dataset = datasets.ImageFolder(data / "train", transform=transform)
    val_dataset = datasets.ImageFolder(data / "val", transform=transform)
    test_dataset = datasets.ImageFolder(data / "test", transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def _probe_batch(
    model: Any,
    dataset: Any,
    device: Any,
    batch_size: int,
    optimizer: Any,
    criterion: Any,
    use_amp: bool,
) -> float:
    """Run one forward and backward pass to test whether a batch fits."""
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    images, targets = next(iter(loader))
    images = images.to(device)
    targets = targets.to(device)
    optimizer.zero_grad(set_to_none=True)
    import torch

    with torch.amp.autocast("cuda", enabled=use_amp):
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
    use_amp: bool,
) -> float:
    """Train for one epoch and return the mean loss."""
    import torch

    model.train()
    total_loss = 0.0
    total_rows = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = criterion(model(images), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach()) * len(images)
        total_rows += len(images)
    return total_loss / max(total_rows, 1)


def _predict(
    model: Any,
    loader: Any,
    device: Any,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return probabilities, integer labels and milliseconds per image."""
    import torch

    model.eval()
    probability_batches = []
    label_batches = []
    rows = 0
    started = time.perf_counter()
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            logits = model(images)
            probability_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
            label_batches.append(targets.numpy())
            rows += len(targets)
    elapsed = time.perf_counter() - started
    probabilities = np.concatenate(probability_batches, axis=0)
    labels = np.concatenate(label_batches, axis=0)
    milliseconds = elapsed / max(rows, 1) * 1000.0
    return probabilities, labels, milliseconds


def _accuracy(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Accuracy from integer labels and a probability matrix."""
    return float(np.mean(np.argmax(probabilities, axis=1) == labels))


def _model_size_mb(model: Any) -> float:
    """Sum the bytes of parameters and buffers."""
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        total += tensor.numel() * tensor.element_size()
    return round(total / (1024 * 1024), 3)


def _run_smoke(args: argparse.Namespace) -> int:
    """Write synthetic predictions without touching a dataset."""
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
    """Train a baseline on mini pets and evaluate it once."""
    import torch
    import torch.nn as nn

    data = args.data
    if args.prepare:
        from labkit import prepare_pets_mini

        logger.info("Preparing mini pets in %s (network required)", data)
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
            logger.error(
                "Missing %s. Run with --prepare once (network), or prepare it with "
                "python -m evaltk.train_baseline --prepare.",
                data / split,
            )
            return 2

    set_seed(args.seed)
    device = get_device()
    logger.info("Device: %s", device)
    started = time.perf_counter()

    scratch_train, _, _ = _loaders(data, args.image_size, args.batch_size)
    classes = list(scratch_train.dataset.classes)
    model = _build_model(args.arch, len(classes), args.pretrained).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    probe_dataset = scratch_train.dataset
    batch_size, result = auto_batch_size(
        lambda size: _probe_batch(
            model,
            probe_dataset,
            device,
            size,
            optimizer,
            criterion,
            use_amp,
        ),
        start=args.batch_size,
    )
    if result is None:
        logger.error("Could not run even a batch size of 1; check memory.")
        return 2
    logger.info("Using batch size %d", batch_size)

    train_loader, val_loader, test_loader = _loaders(data, args.image_size, batch_size)
    for epoch in range(1, args.epochs + 1):
        loss = _train_epoch(model, train_loader, device, optimizer, criterion, scaler, use_amp)
        val_probabilities, val_labels, _ = _predict(model, val_loader, device)
        logger.info(
            "Epoch %d/%d: loss %.4f, validation accuracy %.4f",
            epoch,
            args.epochs,
            loss,
            _accuracy(val_labels, val_probabilities),
        )

    probabilities, labels, milliseconds = _predict(model, test_loader, device)
    test_accuracy = _accuracy(labels, probabilities)
    predicted = np.argmax(probabilities, axis=1)
    files = [str(path) for path, _ in test_loader.dataset.samples]
    meta = {
        "model": f"{args.arch} baseline",
        "architecture": args.arch,
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "ms_per_image": round(milliseconds, 3),
        "size_mb": _model_size_mb(model),
        "source": str(data),
        "epochs": args.epochs,
        "image_size": args.image_size,
        "seed": args.seed,
        "pretrained": bool(args.pretrained),
    }
    out = args.out
    prediction_path = save_predictions(
        out / "predictions.npz",
        y_true=np.asarray([classes[index] for index in labels]),
        y_pred=np.asarray([classes[index] for index in predicted]),
        probs=probabilities,
        classes=classes,
        files=files,
        meta=meta,
    )
    seconds = round(time.perf_counter() - started, 2)
    write_run_summary(
        out,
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
    logger.info("Test accuracy %.4f in %.1f s", test_accuracy, seconds)
    logger.info("Predictions: %s", prediction_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the parser for the baseline trainer."""
    parser = argparse.ArgumentParser(
        prog="python -m evaltk.train_baseline",
        description=(
            "Train a SmallCNN or ResNet-18 head on mini pets and write predictions.npz, "
            "or use --smoke for synthetic predictions without a dataset."
        ),
    )
    parser.add_argument("--data", type=Path, default=MODULE_ROOT / "data" / "pets_mini")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arch", choices=("smallcnn", "resnet18"), default="resnet18")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Start ResNet-18 from ImageNet weights (downloads weights).",
    )
    parser.add_argument("--prepare", action="store_true", help="Download and build mini pets.")
    parser.add_argument(
        "--per-class", type=int, default=60, help="Images per class when preparing."
    )
    parser.add_argument("--smoke", action="store_true", help="Synthetic predictions, no training.")
    parser.add_argument(
        "--simulate-8gb",
        action="store_true",
        help="Cap CUDA memory as if the GPU had 8 GB (for authors testing the budget).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the baseline trainer or the synthetic smoke path."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    if args.simulate_8gb:
        simulate_memory_limit(8.0)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        return _run_smoke(args)
    return _run_full(args)


if __name__ == "__main__":
    sys.exit(main())
