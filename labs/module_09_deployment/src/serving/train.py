"""Reusable classifier training and export for the serving API."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import torch
from labkit import (
    auto_batch_size,
    describe_hardware,
    get_device,
    load_yaml,
    make_synthetic_imagefolder,
    peak_memory_gb,
    prepare_pets_mini,
    reset_peak_memory,
    resolve_precision,
    set_seed,
    simulate_memory_limit,
    write_run_summary,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2

from serving.loading import build_model, default_meta, save_model
from serving.preprocessing import build_eval_transform

logger = logging.getLogger("serving.train")
MODULE_ROOT = Path(__file__).resolve().parents[2]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_train_transform(image_size: int) -> Any:
    """Build the light augmentation transform for training."""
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
    """Train or evaluate the model for one pass over the loader."""
    precision = precision or resolve_precision("auto", device)
    training = optimizer is not None
    non_blocking = device.type == "cuda"
    model.train(training)
    total_loss = 0.0
    correct = 0
    seen = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch_index, (images, labels) in enumerate(loader):
            if limit_batches is not None and batch_index >= limit_batches:
                break
            images = images.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            if optimizer is not None:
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


def _clone_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached copy of the model state."""
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _prepare_data_dir(
    data_dir: Path,
    download_root: Path,
    *,
    smoke: bool,
    download: bool,
    per_class: int,
    seed: int,
) -> None:
    """Create or validate the training dataset directory."""
    if smoke:
        make_synthetic_imagefolder(
            data_dir, classes=("cat", "dog"), per_class=20, size=64, seed=seed
        )
        return
    if (data_dir / "train").is_dir():
        return
    if not download:
        raise FileNotFoundError(
            f"Dataset not found: {data_dir / 'train'}. "
            "Run with --download (needs internet) or pass --data."
        )
    prepare_pets_mini(
        dest=data_dir,
        download_root=download_root,
        per_class=per_class,
        download=True,
        seed=seed,
    )


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool,
    pin_memory: bool,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Create a single process DataLoader."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )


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
    """Train the classifier and write checkpoint, metadata and summary."""
    started = time.perf_counter()
    set_seed(seed)
    _prepare_data_dir(
        data_dir,
        download_root,
        smoke=smoke,
        download=download,
        per_class=per_class,
        seed=seed,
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
    counts = {
        "n_train": len(train_dataset),
        "n_val": len(val_dataset),
        "n_test": len(test_dataset),
    }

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
    train_loader = _make_loader(
        train_dataset,
        batch_size,
        shuffle=True,
        pin_memory=use_pin,
        generator=generator,
    )
    val_loader = _make_loader(val_dataset, batch_size, shuffle=False, pin_memory=use_pin)
    test_loader = _make_loader(test_dataset, batch_size, shuffle=False, pin_memory=use_pin)

    best_state = _clone_state(model)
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
            best_state = _clone_state(model)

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
        **counts,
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
                **counts,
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


def _resolve(path: str | Path) -> Path:
    """Resolve a CLI path relative to the module root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (MODULE_ROOT / candidate)


def _pick(value: Any, fallback: Any) -> Any:
    """Return value when set and fallback otherwise."""
    return fallback if value is None else value


def main(argv: list[str] | None = None) -> int:
    """Train, evaluate and export a checkpoint from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="synthetic data, one epoch, CPU")
    parser.add_argument("--data", default=None, help="ImageFolder root (default: data/pets_mini)")
    parser.add_argument("--out", default=None, help="export folder")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--config", default=str(MODULE_ROOT / "configs" / "train.yaml"))
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--architecture", default=None, choices=("small_cnn", "resnet18"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, help="cpu, cuda or mps")
    parser.add_argument(
        "--download", action="store_true", help="build data/pets_mini with torchvision"
    )
    parser.add_argument(
        "--per-class", type=int, default=None, help="images per class when downloading"
    )
    parser.add_argument("--simulate-8gb", action="store_true")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument(
        "--limit-batches", type=int, default=None, help="debug: stop each epoch early"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config_file = _resolve(args.config)
    config = load_yaml(config_file) if config_file.exists() else {}
    section = config.get("smoke" if args.smoke else "full", {})

    data_dir = (
        _resolve(args.data)
        if args.data
        else _resolve(section.get("data", "data/smoke_dataset" if args.smoke else "data/pets_mini"))
    )
    out_dir = (
        _resolve(args.out)
        if args.out
        else (MODULE_ROOT / "outputs" / ("smoke_model" if args.smoke else "model"))
    )
    default_image_size = 64 if args.smoke else 160
    default_epochs = 1 if args.smoke else 3
    default_batch_size = 8 if args.smoke else 32

    try:
        result = train_and_export(
            data_dir=data_dir,
            out_dir=out_dir,
            download_root=MODULE_ROOT / "data",
            smoke=bool(args.smoke),
            download=bool(args.download),
            per_class=_pick(args.per_class, int(section.get("per_class", 200))),
            architecture=args.architecture or str(section.get("architecture", "small_cnn")),
            image_size=_pick(args.image_size, int(section.get("image_size", default_image_size))),
            epochs=_pick(args.epochs, int(section.get("epochs", default_epochs))),
            batch_size=_pick(args.batch_size, int(section.get("batch_size", default_batch_size))),
            learning_rate=_pick(args.learning_rate, float(section.get("learning_rate", 1e-3))),
            seed=_pick(args.seed, int(section.get("seed", 42))),
            device_name=args.device,
            simulate_8gb=bool(args.simulate_8gb),
            version=args.version,
            limit_batches=args.limit_batches,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    metrics = result["metrics"]
    print("Training complete")
    print(f"  classes:   {result['classes']}")
    print(f"  val acc:   {metrics['best_val_accuracy']:.2%}")
    print(f"  test acc:  {metrics['test_accuracy']:.2%}")
    print(f"  seconds:   {result['seconds']:.1f}")
    print(f"  checkpoint:{result['checkpoint']}")
    print(f"  metadata:  {result['meta']}")
    print(f"  summary:   {result['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
