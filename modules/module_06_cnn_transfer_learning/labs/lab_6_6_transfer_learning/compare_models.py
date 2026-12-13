"""Lab 6.6: transfer learning with ResNet-18 and MobileNetV3-Small.

The full run downloads ImageNet weights and evaluates the current torchvision
weights API: ``weights=ResNet18_Weights.DEFAULT``, ``weights.transforms()`` and
a replaced ``fc`` head. ResNet-18 is first trained with a frozen backbone, then
layer4 is unfrozen with a smaller learning rate. SmallCNN from scratch is the
baseline.

Fast synthetic version (random weights, no download)::

    python labs/lab_6_6_transfer_learning/compare_models.py --smoke

Full version::

    python labs/lab_6_6_transfer_learning/compare_models.py --include-mobilenet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from labkit import make_synthetic_imagefolder, set_seed, write_run_summary

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from cnnlab import viz  # noqa: E402
from cnnlab.config import DataConfig, ModelConfig, RunConfig, TrainConfig  # noqa: E402
from cnnlab.models import get_weights  # noqa: E402
from cnnlab.train import run_training  # noqa: E402


def make_data_config(args: argparse.Namespace) -> DataConfig:
    """Return the synthetic smoke source or the full CIFAR-10 source."""
    if args.smoke:
        root = MODULE_ROOT / "outputs" / "lab_6_6" / "synthetic_data"
        make_synthetic_imagefolder(root, classes=["cat", "dog", "bird"], per_class=15, size=48)
        return DataConfig(
            source="imagefolder",
            root=str(root),
            image_size=32,
            val_fraction=0.2,
            test_fraction=0.2,
            download=False,
            augment=True,
            num_workers=0,
            seed=42,
        )
    return DataConfig(
        source="cifar10",
        root=str(MODULE_ROOT / "data" / "cifar10"),
        image_size=224,
        per_class=200,
        val_fraction=0.15,
        test_fraction=0.15,
        download=True,
        augment=True,
        num_workers=None,
        seed=42,
    )


def make_train_config(
    args: argparse.Namespace,
    *,
    run_name: str,
    epochs: int,
    lr: float,
    backbone_lr: float | None,
    output_dir: Path,
) -> TrainConfig:
    """Build a training config shared by all comparison models."""
    return TrainConfig(
        epochs=epochs,
        batch_size=32,
        lr=lr,
        backbone_lr=backbone_lr,
        optimizer="adam",
        weight_decay=1e-4,
        momentum=0.9,
        label_smoothing=0.0,
        scheduler="plateau",
        scheduler_patience=1,
        early_stopping_patience=1,
        amp=True,
        grad_clip=1.0,
        seed=42,
        max_steps=1 if args.smoke else None,
        auto_batch=not args.smoke,
        output_dir=str(output_dir),
        run_name=run_name,
    )


def config_for(
    args: argparse.Namespace,
    data: DataConfig,
    model: ModelConfig,
    *,
    run_name: str,
    epochs: int,
    lr: float,
    backbone_lr: float | None,
    output_dir: Path,
) -> RunConfig:
    """Assemble a :class:`RunConfig` from one model choice."""
    train = make_train_config(
        args,
        run_name=run_name,
        epochs=epochs,
        lr=lr,
        backbone_lr=backbone_lr,
        output_dir=output_dir,
    )
    return RunConfig(
        run_name=run_name,
        description=f"Lab 6.6 comparison: {model.name}",
        data=data,
        model=model,
        train=train,
    )


def comparison_row(
    name: str, result: dict[str, Any], notes: str, seconds: float | None = None
) -> dict[str, Any]:
    """Flatten one training result into a CSV-friendly row."""
    metrics = result["metrics"]
    return {
        "model": name,
        "val_accuracy": round(float(metrics["best_val_accuracy"]), 4),
        "test_accuracy": round(float(metrics["test_accuracy"]), 4),
        "trainable_parameters": int(result["trainable_parameters"]),
        "seconds": round(float(seconds if seconds is not None else result["seconds"]), 2),
        "peak_memory_gb": result["peak_memory_gb"],
        "notes": notes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Frozen backbone versus fine-tuning")
    parser.add_argument("--smoke", action="store_true", help="random weights on synthetic data")
    parser.add_argument("--device", default=None, help="cpu, cuda or auto")
    parser.add_argument("--include-mobilenet", action="store_true", help="add MobileNetV3-Small")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_6"),
        help="artefact folder",
    )
    args = parser.parse_args(argv)
    set_seed(42)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = make_data_config(args)
    pretrained = not args.smoke
    epochs = 1 if args.smoke else 3
    rows: list[dict[str, Any]] = []
    if pretrained:
        weights = get_weights("resnet18", True)
        print(f"Weights: {weights}")
        print(f"Preprocessing from the weights enum: {weights.transforms()}")
    else:
        print("Smoke mode: weights=None, so the preprocessing falls back to ImageNet statistics.")

    small_model = ModelConfig(
        name="small_cnn", pretrained=False, dropout=0.3, base_channels=16, hidden=128
    )
    small_config = config_for(
        args,
        data,
        small_model,
        run_name="smallcnn_scratch",
        epochs=1 if args.smoke else 4,
        lr=1e-3,
        backbone_lr=None,
        output_dir=output_dir,
    )
    print("\n== SmallCNN from scratch ==")
    small_result = run_training(small_config, device=args.device)
    rows.append(comparison_row("SmallCNN (scratch)", small_result, "no pretrained weights"))

    feature_model = ModelConfig(
        name="resnet18", pretrained=pretrained, freeze_backbone=True, dropout=0.0
    )
    feature_config = config_for(
        args,
        data,
        feature_model,
        run_name="resnet18_feature_extraction",
        epochs=epochs,
        lr=1e-3,
        backbone_lr=None,
        output_dir=output_dir,
    )
    print("\n== ResNet-18 feature extraction (frozen backbone) ==")
    feature_result = run_training(feature_config, device=args.device)
    rows.append(
        comparison_row(
            "ResNet-18 feature extraction",
            feature_result,
            "backbone frozen, head trained",
        )
    )

    finetune_model = ModelConfig(
        name="resnet18",
        pretrained=pretrained,
        unfreeze_layer4=True,
        dropout=0.0,
    )
    finetune_config = config_for(
        args,
        data,
        finetune_model,
        run_name="resnet18_finetune",
        epochs=epochs,
        lr=1e-3,
        backbone_lr=1e-4,
        output_dir=output_dir,
    )
    print("\n== ResNet-18 fine-tuning (layer4 + head, discriminative lr) ==")
    finetune_result = run_training(
        finetune_config,
        device=args.device,
        init_checkpoint=Path(feature_result["run_dir"]) / "best.pt",
    )
    combined_seconds = float(feature_result["seconds"]) + float(finetune_result["seconds"])
    rows.append(
        comparison_row(
            "ResNet-18 fine-tuned",
            finetune_result,
            "layer4 lr=1e-4, head lr=1e-3; time includes both stages",
            seconds=combined_seconds,
        )
    )

    if args.include_mobilenet:
        mobile_model = ModelConfig(
            name="mobilenet_v3_small",
            pretrained=pretrained,
            freeze_backbone=True,
            dropout=0.0,
        )
        mobile_config = config_for(
            args,
            data,
            mobile_model,
            run_name="mobilenetv3_small",
            epochs=epochs,
            lr=1e-3,
            backbone_lr=None,
            output_dir=output_dir,
        )
        print("\n== MobileNetV3-Small feature extraction ==")
        mobile_result = run_training(mobile_config, device=args.device)
        rows.append(comparison_row("MobileNetV3-Small", mobile_result, "smaller frozen backbone"))

    print("\n== Comparison ==")
    header = f"{'model':<30}{'val acc':>9}{'test acc':>10}{'params':>12}{'seconds':>10}"
    print(header)
    for row in rows:
        print(
            f"{row['model']:<30}{row['val_accuracy']:>9.3f}{row['test_accuracy']:>10.3f}"
            f"{row['trainable_parameters']:>12,}{row['seconds']:>10.1f}"
        )

    csv_path = output_dir / "comparison.csv"
    import csv

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chart_values = {
        row["model"]: {
            "accuracy": row["val_accuracy"],
            "trainable_parameters": row["trainable_parameters"],
            "seconds": row["seconds"],
        }
        for row in rows
    }
    chart = viz.plot_comparison(chart_values, output_dir / "comparison.png")
    summary_path = write_run_summary(
        output_dir / "comparison_summary",
        device=small_result["device"],
        peak_memory_gb=small_result["peak_memory_gb"],
        batch_size=32,
        image_size=data.image_size,
        epochs=epochs,
        seconds=sum(row["seconds"] for row in rows),
        metrics={"best_val_accuracy": max(row["val_accuracy"] for row in rows)},
        config={"lab": "6.6", "smoke": args.smoke, "pretrained": pretrained},
        extra={"models": rows},
    )
    print(f"\nCSV    : {csv_path}")
    print(f"Chart  : {chart}")
    print(f"Summary: {summary_path}")
    print(
        "\nTransfer learning keeps the eyes that already see and trains the decision. "
        "Fine-tuning helps only when the new images differ from ImageNet."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
