"""Train a tiny image classifier and export it for the API.

Run from the module root::

    python labs/lab_9_1_save_load/train_for_api.py --smoke
    python labs/lab_9_1_save_load/train_for_api.py --download

Smoke mode generates synthetic images, trains for one epoch on CPU and writes
``outputs/smoke_model/``. Full mode expects an ImageFolder dataset under
``data/pets_mini`` (or use ``--download`` to build it with torchvision).

The export is a ``state_dict`` plus ``model_meta.json``: class order, image size,
normalisation, architecture, version, training date and git commit.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

MODULE_ROOT = Path(__file__).resolve().parents[2]
for path in (MODULE_ROOT / "src",):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402
from labkit import (  # noqa: E402
    auto_batch_size,
    describe_hardware,
    get_device,
    make_synthetic_imagefolder,
    peak_memory_gb,
    set_seed,
    simulate_memory_limit,
    write_run_summary,
)
from serving.loading import default_meta, save_model  # noqa: E402
from serving.preprocessing import build_eval_transform  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision.datasets import ImageFolder  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

logger = logging.getLogger("train_for_api")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _resolve(path: str | Path) -> Path:
    """Resolve a path relative to the module root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (MODULE_ROOT / candidate)


def _build_train_transform(image_size: int) -> Any:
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


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    limit_batches: int | None = None,
) -> tuple[float, float]:
    """Train or evaluate for one pass over the loader."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct = 0
    seen = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch_index, (images, labels) in enumerate(loader):
            if limit_batches is not None and batch_index >= limit_batches:
                break
            images = images.to(device)
            labels = labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if scaler is not None:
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


def main() -> int:
    """Train, evaluate and export the checkpoint and metadata."""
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
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from labkit import load_yaml

    config_file = _resolve(args.config)
    config = load_yaml(config_file) if config_file.exists() else {}
    section = config.get("smoke" if args.smoke else "full", {})
    seed = args.seed if args.seed is not None else int(section.get("seed", 42))
    architecture = args.architecture or str(section.get("architecture", "small_cnn"))
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else float(section.get("learning_rate", 1e-3))
    )
    per_class = args.per_class if args.per_class is not None else int(section.get("per_class", 200))
    started = time.perf_counter()
    set_seed(seed)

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
    image_size = args.image_size or int(section.get("image_size", 64 if args.smoke else 160))
    epochs = args.epochs or int(section.get("epochs", 1 if args.smoke else 3))
    batch_size = args.batch_size or int(section.get("batch_size", 8 if args.smoke else 32))

    if args.smoke:
        make_synthetic_imagefolder(
            data_dir,
            classes=("cat", "dog"),
            per_class=20,
            size=64,
            seed=seed,
        )
        logger.info("Generated synthetic smoke dataset at %s", data_dir)
    elif not (data_dir / "train").is_dir():
        if args.download:
            from labkit import prepare_pets_mini

            prepare_pets_mini(
                dest=data_dir,
                download_root=MODULE_ROOT / "data",
                per_class=per_class,
                download=True,
                seed=seed,
            )
            logger.info("Built mini pets dataset at %s", data_dir)
        else:
            raise SystemExit(
                f"Dataset not found: {data_dir / 'train'}. "
                "Run with --download (needs internet) or pass --data."
            )

    device = get_device(args.device)
    if args.simulate_8gb:
        simulate_memory_limit(8.0)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    logger.info("Training on %s at %d px, batch %d", device, image_size, batch_size)

    train_dataset = ImageFolder(
        data_dir / "train",
        transform=_build_train_transform(image_size),
    )
    eval_transform = build_eval_transform(image_size, list(MEAN), list(STD))
    val_dataset = ImageFolder(data_dir / "val", transform=eval_transform)
    test_dir = data_dir / "test"
    test_dataset = (
        ImageFolder(test_dir, transform=eval_transform) if test_dir.is_dir() else val_dataset
    )
    if val_dataset.classes != train_dataset.classes:
        raise SystemExit("train and val folders have different class names")
    classes = list(train_dataset.classes)

    from serving.loading import build_model

    model = build_model(architecture, len(classes)).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    if device.type == "cuda":

        def probe(size: int) -> float:
            """Run one step at a candidate batch size to measure GPU memory."""
            images = torch.randn(size, 3, image_size, image_size, device=device)
            labels = torch.randint(0, len(classes), (size,), device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(images), labels)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            optimizer.zero_grad(set_to_none=True)
            return float(loss.detach())

        chosen, _ = auto_batch_size(probe, start=batch_size, min_batch=1)
        if chosen != batch_size:
            logger.warning("Lowered batch size from %d to %d after an OOM.", batch_size, chosen)
        batch_size = chosen

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_val_accuracy = -1.0
    history: list[dict[str, float]] = []
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            scaler,
            limit_batches=args.limit_batches,
        )
        val_loss, val_accuracy = _run_epoch(
            model,
            val_loader,
            criterion,
            device,
            None,
            scaler,
            limit_batches=args.limit_batches,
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
        logger.info(
            "epoch %d/%d train loss %.3f acc %.3f | val loss %.3f acc %.3f",
            epoch,
            epochs,
            train_loss,
            train_accuracy,
            val_loss,
            val_accuracy,
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_loss, test_accuracy = _run_epoch(
        model,
        test_loader,
        criterion,
        device,
        None,
        scaler,
        limit_batches=args.limit_batches,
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
        version=args.version,
        mean=MEAN,
        std=STD,
        model_name="Pet species classifier" if not args.smoke else "Smoke test classifier",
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
                "source": "synthetic" if args.smoke else "ImageFolder",
            },
            "training": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "device": str(device),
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
            "smoke": args.smoke,
            "data": str(data_dir),
        },
        extra={"history": history, "checkpoint": str(paths["checkpoint"])},
    )

    print("Training complete")
    print(f"  classes:   {classes}")
    print(f"  val acc:   {metrics['best_val_accuracy']:.2%}")
    print(f"  test acc:  {metrics['test_accuracy']:.2%}")
    print(f"  seconds:   {seconds:.1f}")
    print(f"  checkpoint:{paths['checkpoint']}")
    print(f"  metadata:  {paths['meta']}")
    print(f"  summary:   {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
