"""Typed YAML configuration loading and validation for Module 6."""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from labkit import load_yaml

logger = logging.getLogger(__name__)

DATA_SOURCES = ("synthetic", "cifar10", "imagefolder")
MODEL_NAMES = ("small_cnn", "resnet18", "mobilenet_v3_small")
OPTIMIZERS = ("sgd", "adam", "adamw")
SCHEDULERS = ("none", "plateau", "cosine")


class ConfigError(ValueError):
    """Raised when an experiment YAML config is invalid or inconsistent."""


@dataclass(frozen=True)
class DataConfig:
    """Dataset source, split fractions, resolution, and loader options."""

    source: str = "synthetic"
    root: str = "data/synthetic"
    classes: list[str] | None = None
    per_class: int | None = None
    image_size: int = 224
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    download: bool = False
    augment: bool = True
    num_workers: int | None = None
    seed: int = 42


@dataclass(frozen=True)
class ModelConfig:
    """Model family, pretrained weight flags, and SmallCNN capacity settings."""

    name: str = "small_cnn"
    pretrained: bool = False
    freeze_backbone: bool = False
    unfreeze_layer4: bool = False
    dropout: float = 0.3
    base_channels: int = 16
    hidden: int = 128


@dataclass(frozen=True)
class TrainConfig:
    """Optimizer, schedule, mixed precision, and output settings."""

    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-3
    backbone_lr: float | None = None
    optimizer: str = "adam"
    weight_decay: float = 0.0
    momentum: float = 0.9
    label_smoothing: float = 0.0
    scheduler: str = "none"
    scheduler_patience: int = 2
    early_stopping_patience: int = 5
    amp: bool = True
    grad_clip: float | None = 1.0
    seed: int = 42
    max_steps: int | None = None
    auto_batch: bool = True
    output_dir: str = "outputs"
    run_name: str = "run"


@dataclass(frozen=True)
class RunConfig:
    """Top level configuration pairing data, model, and training settings."""

    run_name: str = "run"
    description: str = ""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration as a nested dictionary."""
        return dataclasses.asdict(self)


def _check_unknown(mapping: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in '{name}': {', '.join(unknown)}")


def _coerce(value: Any, expected: type, where: str) -> Any:
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if expected is int and isinstance(value, bool):
        raise ConfigError(f"'{where}' must be an integer, not a boolean")
    if not isinstance(value, expected):
        raise ConfigError(f"'{where}' must be {expected.__name__}, got {type(value).__name__}")
    return value


def _extract_fields(raw: Any, cls: type, section: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"'{section}' must be a mapping")
    allowed = {f.name for f in dataclasses.fields(cls)}
    _check_unknown(raw, allowed, section)
    defaults = cls()
    return {name: raw.get(name, getattr(defaults, name)) for name in allowed}


def _parse_data(raw: Any) -> DataConfig:
    v = _extract_fields(raw, DataConfig, "data")
    source = _coerce(v["source"], str, "data.source")
    if source not in DATA_SOURCES:
        raise ConfigError(f"data.source must be one of {DATA_SOURCES}, got {source!r}")
    root = _coerce(v["root"], str, "data.root")
    if not root:
        raise ConfigError("data.root must not be empty")

    classes = v["classes"]
    if classes is not None:
        if (
            not isinstance(classes, list)
            or not classes
            or not all(isinstance(c, str) for c in classes)
        ):
            raise ConfigError("data.classes must be a non-empty list of strings or null")
        classes = list(classes)

    per_class = None if v["per_class"] is None else _coerce(v["per_class"], int, "data.per_class")
    if per_class is not None and per_class < 1:
        raise ConfigError("data.per_class must be positive")
    if source == "synthetic" and per_class is not None and per_class < 3:
        raise ConfigError("synthetic data needs data.per_class >= 3")

    image_size = _coerce(v["image_size"], int, "data.image_size")
    if not 32 <= image_size <= 1024:
        raise ConfigError("data.image_size must be between 32 and 1024")

    val_fraction = _coerce(v["val_fraction"], float, "data.val_fraction")
    test_fraction = _coerce(v["test_fraction"], float, "data.test_fraction")
    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ConfigError("split fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ConfigError("data.val_fraction + data.test_fraction must be below 1")

    workers = (
        None if v["num_workers"] is None else _coerce(v["num_workers"], int, "data.num_workers")
    )
    if workers is not None and workers < 0:
        raise ConfigError("data.num_workers must be zero or positive")
    seed = _coerce(v["seed"], int, "data.seed")
    if seed < 0:
        raise ConfigError("data.seed must be non-negative")

    return DataConfig(
        source=source,
        root=root,
        classes=classes,
        per_class=per_class,
        image_size=image_size,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        download=_coerce(v["download"], bool, "data.download"),
        augment=_coerce(v["augment"], bool, "data.augment"),
        num_workers=workers,
        seed=seed,
    )


def _parse_model(raw: Any) -> ModelConfig:
    v = _extract_fields(raw, ModelConfig, "model")
    name = _coerce(v["name"], str, "model.name")
    if name not in MODEL_NAMES:
        raise ConfigError(f"model.name must be one of {MODEL_NAMES}, got {name!r}")
    freeze = _coerce(v["freeze_backbone"], bool, "model.freeze_backbone")
    unfreeze = _coerce(v["unfreeze_layer4"], bool, "model.unfreeze_layer4")
    if freeze and unfreeze:
        raise ConfigError("model.freeze_backbone and model.unfreeze_layer4 are exclusive")
    if name == "small_cnn" and (freeze or unfreeze):
        raise ConfigError("freezing is only meaningful for pretrained backbones")
    dropout = _coerce(v["dropout"], float, "model.dropout")
    if not 0.0 <= dropout < 1.0:
        raise ConfigError("model.dropout must be in [0, 1)")
    base_channels = _coerce(v["base_channels"], int, "model.base_channels")
    if base_channels < 4:
        raise ConfigError("model.base_channels must be at least 4")
    hidden = _coerce(v["hidden"], int, "model.hidden")
    if hidden < 8:
        raise ConfigError("model.hidden must be at least 8")

    return ModelConfig(
        name=name,
        pretrained=_coerce(v["pretrained"], bool, "model.pretrained"),
        freeze_backbone=freeze,
        unfreeze_layer4=unfreeze,
        dropout=dropout,
        base_channels=base_channels,
        hidden=hidden,
    )


def _parse_train(raw: Any) -> TrainConfig:
    v = _extract_fields(raw, TrainConfig, "train")
    epochs = _coerce(v["epochs"], int, "train.epochs")
    batch_size = _coerce(v["batch_size"], int, "train.batch_size")
    lr = _coerce(v["lr"], float, "train.lr")
    backbone_lr = (
        None if v["backbone_lr"] is None else _coerce(v["backbone_lr"], float, "train.backbone_lr")
    )
    optimizer = _coerce(v["optimizer"], str, "train.optimizer")
    weight_decay = _coerce(v["weight_decay"], float, "train.weight_decay")
    momentum = _coerce(v["momentum"], float, "train.momentum")
    label_smoothing = _coerce(v["label_smoothing"], float, "train.label_smoothing")
    scheduler = _coerce(v["scheduler"], str, "train.scheduler")
    scheduler_patience = _coerce(v["scheduler_patience"], int, "train.scheduler_patience")
    early_patience = _coerce(v["early_stopping_patience"], int, "train.early_stopping_patience")
    grad_clip = (
        None if v["grad_clip"] is None else _coerce(v["grad_clip"], float, "train.grad_clip")
    )
    seed = _coerce(v["seed"], int, "train.seed")
    max_steps = None if v["max_steps"] is None else _coerce(v["max_steps"], int, "train.max_steps")
    output_dir = _coerce(v["output_dir"], str, "train.output_dir")
    run_name = _coerce(v["run_name"], str, "train.run_name")

    if epochs < 1 or batch_size < 1:
        raise ConfigError("train.epochs and train.batch_size must be >= 1")
    if lr <= 0 or (backbone_lr is not None and backbone_lr <= 0):
        raise ConfigError("learning rates must be positive")
    if optimizer not in OPTIMIZERS:
        raise ConfigError(f"train.optimizer must be one of {OPTIMIZERS}")
    if scheduler not in SCHEDULERS:
        raise ConfigError(f"train.scheduler must be one of {SCHEDULERS}")
    if weight_decay < 0 or scheduler_patience < 0 or early_patience < 0 or seed < 0:
        raise ConfigError("weight_decay, patience values, and seed must be non-negative")
    if not 0.0 <= momentum < 1.0 or not 0.0 <= label_smoothing < 1.0:
        raise ConfigError("momentum and label_smoothing must be in [0, 1)")
    if grad_clip is not None and grad_clip <= 0:
        raise ConfigError("train.grad_clip must be positive or null")
    if max_steps is not None and max_steps < 1:
        raise ConfigError("train.max_steps must be positive or null")
    if not output_dir or not run_name:
        raise ConfigError("train.output_dir and train.run_name must not be empty")

    return TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        backbone_lr=backbone_lr,
        optimizer=optimizer,
        weight_decay=weight_decay,
        momentum=momentum,
        label_smoothing=label_smoothing,
        scheduler=scheduler,
        scheduler_patience=scheduler_patience,
        early_stopping_patience=early_patience,
        amp=_coerce(v["amp"], bool, "train.amp"),
        grad_clip=grad_clip,
        seed=seed,
        max_steps=max_steps,
        auto_batch=_coerce(v["auto_batch"], bool, "train.auto_batch"),
        output_dir=output_dir,
        run_name=run_name,
    )


def parse_config(raw: dict[str, Any]) -> RunConfig:
    """Validate a parsed config mapping and return a RunConfig."""
    if not isinstance(raw, dict):
        raise ConfigError("the top level of a config must be a mapping")
    _check_unknown(raw, {"run_name", "description", "data", "model", "train"}, "<root>")

    run_name = raw.get("run_name", "run")
    if not isinstance(run_name, str) or not run_name.strip():
        raise ConfigError("run_name must be a non-empty string")
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ConfigError("description must be a string")

    data = _parse_data(raw.get("data", {}))
    model = _parse_model(raw.get("model", {}))
    train = _parse_train(raw.get("train", {}))
    if train.run_name == "run":
        train = dataclasses.replace(train, run_name=run_name)
    elif train.run_name != run_name:
        raise ConfigError("run_name and train.run_name disagree")
    return RunConfig(
        run_name=run_name, description=description, data=data, model=model, train=train
    )


def load_config(path: str | Path) -> RunConfig:
    """Read and validate one YAML experiment file."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"config not found: {source}")
    try:
        raw = load_yaml(source)
    except Exception as exc:
        raise ConfigError(f"could not read {source}: {exc}") from exc
    try:
        config = parse_config(raw)
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from exc
    logger.info("Loaded config %s (%s / %s)", source, config.model.name, config.data.source)
    return config


def with_overrides(
    config: RunConfig,
    *,
    epochs: int | None = None,
    batch_size: int | None = None,
    image_size: int | None = None,
    run_name: str | None = None,
    output_dir: str | None = None,
) -> RunConfig:
    """Return a copy of config with selected fields overridden."""
    data = (
        dataclasses.replace(config.data, image_size=image_size)
        if image_size is not None
        else config.data
    )
    train = config.train
    if epochs is not None:
        train = dataclasses.replace(train, epochs=epochs)
    if batch_size is not None:
        train = dataclasses.replace(train, batch_size=batch_size)
    if run_name is not None:
        train = dataclasses.replace(train, run_name=run_name)
    if output_dir is not None:
        train = dataclasses.replace(train, output_dir=output_dir)
    return RunConfig(
        run_name=run_name or config.run_name,
        description=config.description,
        data=data,
        model=config.model,
        train=train,
    )


def smoke_override(config: RunConfig) -> RunConfig:
    """Convert any RunConfig into a tiny offline CPU smoke configuration."""
    return RunConfig(
        run_name="smoke",
        description="Synthetic CPU smoke run (no downloads).",
        data=dataclasses.replace(
            config.data,
            source="synthetic",
            root="data/synthetic_smoke",
            classes=["cat", "dog", "bird"],
            per_class=12,
            image_size=32,
            val_fraction=0.2,
            test_fraction=0.2,
            download=False,
            augment=True,
            num_workers=0,
        ),
        model=dataclasses.replace(
            config.model,
            name="small_cnn",
            pretrained=False,
            freeze_backbone=False,
            unfreeze_layer4=False,
            dropout=0.1,
            base_channels=4,
            hidden=16,
        ),
        train=dataclasses.replace(
            config.train,
            epochs=1,
            batch_size=8,
            lr=1e-3,
            backbone_lr=None,
            optimizer="adam",
            weight_decay=0.0,
            label_smoothing=0.0,
            scheduler="none",
            early_stopping_patience=2,
            amp=False,
            grad_clip=1.0,
            max_steps=2,
            auto_batch=False,
            output_dir="outputs",
            run_name="smoke",
        ),
    )
