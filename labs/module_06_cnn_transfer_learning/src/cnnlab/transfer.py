"""Reusable transfer-learning comparison workflow for Lab 6.6."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from labkit import make_synthetic_imagefolder, set_seed, write_run_summary

from cnnlab import viz
from cnnlab.config import DataConfig, ModelConfig, RunConfig, TrainConfig
from cnnlab.models import get_weights
from cnnlab.train import run_training


def build_transfer_data_config(
    module_root: Path,
    *,
    smoke: bool = False,
    synthetic_dir: Path | None = None,
) -> DataConfig:
    """Return synthetic smoke data or full CIFAR-10 data configuration."""
    if smoke:
        root = synthetic_dir or (module_root / "outputs" / "lab_6_6" / "synthetic_data")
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
        root=str(module_root / "data" / "cifar10"),
        image_size=224,
        per_class=200,
        val_fraction=0.15,
        test_fraction=0.15,
        download=True,
        augment=True,
        num_workers=None,
        seed=42,
    )


def build_transfer_run_config(
    data: DataConfig,
    model: ModelConfig,
    *,
    run_name: str,
    epochs: int,
    lr: float,
    backbone_lr: float | None,
    output_dir: Path,
    smoke: bool = False,
) -> RunConfig:
    """Assemble a :class:`RunConfig` shared across transfer-learning variants."""
    train = TrainConfig(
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
        max_steps=1 if smoke else None,
        auto_batch=not smoke,
        output_dir=str(output_dir),
        run_name=run_name,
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
    """Flatten one training result into a CSV-friendly dictionary."""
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


def run_transfer_comparison(
    module_root: Path,
    output_dir: Path,
    *,
    smoke: bool = True,
    device: str | None = None,
    include_mobilenet: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare SmallCNN from scratch, ResNet-18 frozen, ResNet-18 fine-tuned (+ MobileNetV3)."""
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = build_transfer_data_config(
        module_root, smoke=smoke, synthetic_dir=output_dir / "synthetic_data"
    )
    pretrained = not smoke
    epochs = 1 if smoke else 3
    rows: list[dict[str, Any]] = []
    if pretrained:
        get_weights("resnet18", True)

    small_cfg = build_transfer_run_config(
        data,
        ModelConfig(name="small_cnn", pretrained=False, dropout=0.3, base_channels=16, hidden=128),
        run_name="smallcnn_scratch",
        epochs=1 if smoke else 4,
        lr=1e-3,
        backbone_lr=None,
        output_dir=output_dir,
        smoke=smoke,
    )
    small_res = run_training(small_cfg, device=device)
    rows.append(comparison_row("SmallCNN (scratch)", small_res, "no pretrained weights"))

    feat_cfg = build_transfer_run_config(
        data,
        ModelConfig(name="resnet18", pretrained=pretrained, freeze_backbone=True, dropout=0.0),
        run_name="resnet18_feature_extraction",
        epochs=epochs,
        lr=1e-3,
        backbone_lr=None,
        output_dir=output_dir,
        smoke=smoke,
    )
    feat_res = run_training(feat_cfg, device=device)
    rows.append(
        comparison_row("ResNet-18 feature extraction", feat_res, "backbone frozen, head trained")
    )

    fine_cfg = build_transfer_run_config(
        data,
        ModelConfig(name="resnet18", pretrained=pretrained, unfreeze_layer4=True, dropout=0.0),
        run_name="resnet18_finetune",
        epochs=epochs,
        lr=1e-3,
        backbone_lr=1e-4,
        output_dir=output_dir,
        smoke=smoke,
    )
    fine_res = run_training(
        fine_cfg,
        device=device,
        init_checkpoint=Path(feat_res["run_dir"]) / "best.pt",
    )
    rows.append(
        comparison_row(
            "ResNet-18 fine-tuned",
            fine_res,
            "layer4 lr=1e-4, head lr=1e-3; time includes both stages",
            seconds=float(feat_res["seconds"]) + float(fine_res["seconds"]),
        )
    )

    if include_mobilenet:
        mob_cfg = build_transfer_run_config(
            data,
            ModelConfig(
                name="mobilenet_v3_small", pretrained=pretrained, freeze_backbone=True, dropout=0.0
            ),
            run_name="mobilenetv3_small",
            epochs=epochs,
            lr=1e-3,
            backbone_lr=None,
            output_dir=output_dir,
            smoke=smoke,
        )
        mob_res = run_training(mob_cfg, device=device)
        rows.append(comparison_row("MobileNetV3-Small", mob_res, "smaller frozen backbone"))

    csv_path = output_dir / "comparison.csv"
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
        device=small_res["device"],
        peak_memory_gb=small_res["peak_memory_gb"],
        batch_size=32,
        image_size=data.image_size,
        epochs=epochs,
        seconds=sum(row["seconds"] for row in rows),
        metrics={"best_val_accuracy": max(row["val_accuracy"] for row in rows)},
        config={"lab": "6.6", "smoke": smoke, "pretrained": pretrained},
        extra={"models": rows},
    )
    return {
        "rows": rows,
        "csv": str(csv_path),
        "chart": str(chart),
        "summary": str(summary_path),
    }
