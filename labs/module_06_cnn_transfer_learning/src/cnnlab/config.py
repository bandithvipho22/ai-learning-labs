"""Typed configuration objects for the CNN training labs.

Every experiment is described by one YAML file. This module reads that file,
checks the values and returns immutable dataclasses. Unknown keys are rejected
so a typo such as ``learning_rate`` instead of ``lr`` fails loudly instead of
being silently ignored.

Example:
    >>> from cnnlab.config import load_config
    >>> config = load_config("configs/smoke.yaml")
    >>> config.model.name
    'small_cnn'
"""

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
    """Raised when a YAML experiment config is missing or inconsistent."""


@dataclass(frozen=True)
class DataConfig:
    """Where the images come from and how they are prepared.

    Attributes:
        source: ``synthetic``, ``cifar10`` or ``imagefolder``.
        root: Dataset folder. Synthetic images are written here.
        classes: Class names for synthetic or ImageFolder data. ``None`` keeps
            every class that is present.
        per_class: Maximum images per class. ``None`` keeps everything.
        image_size: Square input side length in pixels.
        val_fraction: Fraction of the training split used for validation.
        test_fraction: Fraction of the training split reserved for testing when
            the source has no separate test folder.
        download: Allow torchvision to download CIFAR-10.
        augment: Use random crops, flips and colour jitter while training.
        num_workers: DataLoader workers. ``None`` means 0 on Windows and
            ``min(4, cpu_count)`` elsewhere.
        seed: Sampling seed for synthetic data and CIFAR splits.
    """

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
    """Which network to build and how much of it can learn.

    Attributes:
        name: ``small_cnn``, ``resnet18`` or ``mobilenet_v3_small``.
        pretrained: Load ImageNet weights. Smoke runs use ``False``.
        freeze_backbone: Freeze every pretrained layer and train the new head.
        unfreeze_layer4: Fine-tune only the last residual block plus the head.
        dropout: Dropout probability in the classifier head.
        base_channels: First convolution width of ``SmallCNN``.
        hidden: Hidden width of the ``SmallCNN`` classifier.
    """

    name: str = "small_cnn"
    pretrained: bool = False
    freeze_backbone: bool = False
    unfreeze_layer4: bool = False
    dropout: float = 0.3
    base_channels: int = 16
    hidden: int = 128


@dataclass(frozen=True)
class TrainConfig:
    """Optimiser, schedule and run settings.

    Attributes:
        epochs: Maximum number of epochs.
        batch_size: Effective batch size. When a micro-batch is smaller,
            gradient accumulation keeps this effective size.
        lr: Learning rate for the head (and for a from-scratch model).
        backbone_lr: Smaller learning rate for unfrozen pretrained layers.
        optimizer: ``sgd``, ``adam`` or ``adamw``.
        weight_decay: L2-style regularisation strength.
        momentum: Momentum used by SGD only.
        label_smoothing: Cross-entropy label smoothing in ``[0, 1)``.
        scheduler: ``none``, ``plateau`` or ``cosine``.
        scheduler_patience: Epochs without improvement before a plateau step.
        early_stopping_patience: Stop after this many bad epochs. ``0``
            disables early stopping.
        amp: Use mixed precision on CUDA. Ignored on CPU.
        grad_clip: Global gradient-norm clip. ``None`` disables clipping.
        seed: Random seed for Python, NumPy and PyTorch.
        max_steps: Optional cap on micro-batches per epoch (smoke runs).
        auto_batch: Probe the batch size and back off on CUDA OOM.
        output_dir: Folder that receives ``<run_name>/``.
        run_name: Sub-folder name for this run.
    """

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
    """One complete experiment: data, model and training settings."""

    run_name: str = "run"
    description: str = ""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary of the whole configuration."""
        return dataclasses.asdict(self)


def _require_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"'{name}' must be a mapping")
    return value


def _check_unknown(mapping: dict[str, Any], allowed: set[str], name: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"unknown key(s) in '{name}': {', '.join(unknown)}")


def _coerce(value: Any, expected: type, where: str) -> Any:
    """Check a scalar type, allowing int where a float is expected."""
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if expected is int and isinstance(value, bool):
        raise ConfigError(f"'{where}' must be an integer, not a boolean")
    if not isinstance(value, expected):
        raise ConfigError(f"'{where}' must be {expected.__name__}, got {type(value).__name__}")
    return value


def _optional_int(value: Any, where: str) -> int | None:
    if value is None:
        return None
    return _coerce(value, int, where)


def _optional_float(value: Any, where: str) -> float | None:
    if value is None:
        return None
    return _coerce(value, float, where)


def _parse_data(raw: dict[str, Any]) -> DataConfig:
    allowed = {
        "source",
        "root",
        "classes",
        "per_class",
        "image_size",
        "val_fraction",
        "test_fraction",
        "download",
        "augment",
        "num_workers",
        "seed",
    }
    _check_unknown(raw, allowed, "data")
    defaults = DataConfig()
    values: dict[str, Any] = {}
    for key in allowed:
        values[key] = raw.get(key, getattr(defaults, key))

    source = _coerce(values["source"], str, "data.source")
    if source not in DATA_SOURCES:
        raise ConfigError(f"data.source must be one of {DATA_SOURCES}, got {source!r}")
    root = _coerce(values["root"], str, "data.root")
    if not root:
        raise ConfigError("data.root must not be empty")

    classes = values["classes"]
    if classes is not None:
        if not isinstance(classes, list) or not all(isinstance(item, str) for item in classes):
            raise ConfigError("data.classes must be a list of strings or null")
        if not classes:
            raise ConfigError("data.classes must not be empty")
        classes = list(classes)

    per_class = _optional_int(values["per_class"], "data.per_class")
    if per_class is not None and per_class < 1:
        raise ConfigError("data.per_class must be positive")
    if source == "synthetic" and per_class is not None and per_class < 3:
        raise ConfigError("synthetic data needs data.per_class >= 3")

    image_size = _coerce(values["image_size"], int, "data.image_size")
    if image_size < 32 or image_size > 1024:
        raise ConfigError("data.image_size must be between 32 and 1024")

    val_fraction = _coerce(values["val_fraction"], float, "data.val_fraction")
    test_fraction = _coerce(values["test_fraction"], float, "data.test_fraction")
    if not 0.0 <= val_fraction < 1.0:
        raise ConfigError("data.val_fraction must be in [0, 1)")
    if not 0.0 <= test_fraction < 1.0:
        raise ConfigError("data.test_fraction must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ConfigError("data.val_fraction + data.test_fraction must be below 1")

    download = _coerce(values["download"], bool, "data.download")
    augment = _coerce(values["augment"], bool, "data.augment")
    workers = _optional_int(values["num_workers"], "data.num_workers")
    if workers is not None and workers < 0:
        raise ConfigError("data.num_workers must be zero or positive")
    seed = _coerce(values["seed"], int, "data.seed")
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
        download=download,
        augment=augment,
        num_workers=workers,
        seed=seed,
    )


def _parse_model(raw: dict[str, Any]) -> ModelConfig:
    allowed = {
        "name",
        "pretrained",
        "freeze_backbone",
        "unfreeze_layer4",
        "dropout",
        "base_channels",
        "hidden",
    }
    _check_unknown(raw, allowed, "model")
    defaults = ModelConfig()
    values = {key: raw.get(key, getattr(defaults, key)) for key in allowed}

    name = _coerce(values["name"], str, "model.name")
    if name not in MODEL_NAMES:
        raise ConfigError(f"model.name must be one of {MODEL_NAMES}, got {name!r}")
    pretrained = _coerce(values["pretrained"], bool, "model.pretrained")
    freeze = _coerce(values["freeze_backbone"], bool, "model.freeze_backbone")
    unfreeze = _coerce(values["unfreeze_layer4"], bool, "model.unfreeze_layer4")
    if freeze and unfreeze:
        raise ConfigError("model.freeze_backbone and model.unfreeze_layer4 are exclusive")
    dropout = _coerce(values["dropout"], float, "model.dropout")
    if not 0.0 <= dropout < 1.0:
        raise ConfigError("model.dropout must be in [0, 1)")
    base_channels = _coerce(values["base_channels"], int, "model.base_channels")
    if base_channels < 4:
        raise ConfigError("model.base_channels must be at least 4")
    hidden = _coerce(values["hidden"], int, "model.hidden")
    if hidden < 8:
        raise ConfigError("model.hidden must be at least 8")
    if name == "small_cnn" and (freeze or unfreeze):
        raise ConfigError("freezing is only meaningful for pretrained backbones")
    return ModelConfig(
        name=name,
        pretrained=pretrained,
        freeze_backbone=freeze,
        unfreeze_layer4=unfreeze,
        dropout=dropout,
        base_channels=base_channels,
        hidden=hidden,
    )


def _parse_train(raw: dict[str, Any]) -> TrainConfig:
    allowed = {
        "epochs",
        "batch_size",
        "lr",
        "backbone_lr",
        "optimizer",
        "weight_decay",
        "momentum",
        "label_smoothing",
        "scheduler",
        "scheduler_patience",
        "early_stopping_patience",
        "amp",
        "grad_clip",
        "seed",
        "max_steps",
        "auto_batch",
        "output_dir",
        "run_name",
    }
    _check_unknown(raw, allowed, "train")
    defaults = TrainConfig()
    values = {key: raw.get(key, getattr(defaults, key)) for key in allowed}

    epochs = _coerce(values["epochs"], int, "train.epochs")
    if epochs < 1:
        raise ConfigError("train.epochs must be at least 1")
    batch = _coerce(values["batch_size"], int, "train.batch_size")
    if batch < 1:
        raise ConfigError("train.batch_size must be positive")
    lr = _coerce(values["lr"], float, "train.lr")
    if lr <= 0:
        raise ConfigError("train.lr must be positive")
    backbone_lr = _optional_float(values["backbone_lr"], "train.backbone_lr")
    if backbone_lr is not None and backbone_lr <= 0:
        raise ConfigError("train.backbone_lr must be positive")
    optimizer = _coerce(values["optimizer"], str, "train.optimizer")
    if optimizer not in OPTIMIZERS:
        raise ConfigError(f"train.optimizer must be one of {OPTIMIZERS}")
    weight_decay = _coerce(values["weight_decay"], float, "train.weight_decay")
    if weight_decay < 0:
        raise ConfigError("train.weight_decay must be non-negative")
    momentum = _coerce(values["momentum"], float, "train.momentum")
    if not 0.0 <= momentum < 1.0:
        raise ConfigError("train.momentum must be in [0, 1)")
    smoothing = _coerce(values["label_smoothing"], float, "train.label_smoothing")
    if not 0.0 <= smoothing < 1.0:
        raise ConfigError("train.label_smoothing must be in [0, 1)")
    scheduler = _coerce(values["scheduler"], str, "train.scheduler")
    if scheduler not in SCHEDULERS:
        raise ConfigError(f"train.scheduler must be one of {SCHEDULERS}")
    scheduler_patience = _coerce(values["scheduler_patience"], int, "train.scheduler_patience")
    if scheduler_patience < 0:
        raise ConfigError("train.scheduler_patience must be zero or positive")
    early = _coerce(values["early_stopping_patience"], int, "train.early_stopping_patience")
    if early < 0:
        raise ConfigError("train.early_stopping_patience must be zero or positive")
    amp = _coerce(values["amp"], bool, "train.amp")
    grad_clip = _optional_float(values["grad_clip"], "train.grad_clip")
    if grad_clip is not None and grad_clip <= 0:
        raise ConfigError("train.grad_clip must be positive or null")
    seed = _coerce(values["seed"], int, "train.seed")
    if seed < 0:
        raise ConfigError("train.seed must be non-negative")
    max_steps = _optional_int(values["max_steps"], "train.max_steps")
    if max_steps is not None and max_steps < 1:
        raise ConfigError("train.max_steps must be positive or null")
    auto_batch = _coerce(values["auto_batch"], bool, "train.auto_batch")
    output_dir = _coerce(values["output_dir"], str, "train.output_dir")
    if not output_dir:
        raise ConfigError("train.output_dir must not be empty")
    run_name = _coerce(values["run_name"], str, "train.run_name")
    if not run_name:
        raise ConfigError("train.run_name must not be empty")

    return TrainConfig(
        epochs=epochs,
        batch_size=batch,
        lr=lr,
        backbone_lr=backbone_lr,
        optimizer=optimizer,
        weight_decay=weight_decay,
        momentum=momentum,
        label_smoothing=smoothing,
        scheduler=scheduler,
        scheduler_patience=scheduler_patience,
        early_stopping_patience=early,
        amp=amp,
        grad_clip=grad_clip,
        seed=seed,
        max_steps=max_steps,
        auto_batch=auto_batch,
        output_dir=output_dir,
        run_name=run_name,
    )


def parse_config(raw: dict[str, Any]) -> RunConfig:
    """Validate an already-parsed mapping and return a :class:`RunConfig`.

    Args:
        raw: Dictionary loaded from YAML.

    Returns:
        A validated, immutable run configuration.

    Raises:
        ConfigError: If a key is unknown, missing type or out of range.
    """
    if not isinstance(raw, dict):
        raise ConfigError("the top level of a config must be a mapping")
    allowed = {"run_name", "description", "data", "model", "train"}
    _check_unknown(raw, allowed, "<root>")

    run_name = raw.get("run_name", "run")
    if not isinstance(run_name, str) or not run_name.strip():
        raise ConfigError("run_name must be a non-empty string")
    description = raw.get("description", "")
    if not isinstance(description, str):
        raise ConfigError("description must be a string")

    data = _parse_data(_require_mapping(raw.get("data", {}), "data"))
    model = _parse_model(_require_mapping(raw.get("model", {}), "model"))
    train = _parse_train(_require_mapping(raw.get("train", {}), "train"))
    if train.run_name == "run":
        train = dataclasses.replace(train, run_name=run_name)
    elif train.run_name != run_name:
        raise ConfigError("run_name and train.run_name disagree")
    return RunConfig(
        run_name=run_name, description=description, data=data, model=model, train=train
    )


def load_config(path: str | Path) -> RunConfig:
    """Read and validate one YAML experiment file.

    Args:
        path: YAML file path.

    Returns:
        A validated :class:`RunConfig`.

    Raises:
        FileNotFoundError: If the file does not exist.
        ConfigError: If the YAML is invalid.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"config not found: {source}")
    try:
        raw = load_yaml(source)
    except Exception as exc:  # YAML errors carry useful text for learners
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
    device: str | None = None,
) -> RunConfig:
    """Return a copy of ``config`` with selected command-line overrides.

    Args:
        config: Base configuration.
        epochs: New epoch count.
        batch_size: New effective batch size.
        image_size: New square input size.
        run_name: New run folder name.
        output_dir: New parent output folder.
        device: Accepted for symmetry with the CLI; not stored in YAML.

    Returns:
        A new :class:`RunConfig`.
    """
    del device
    data = config.data
    train = config.train
    if image_size is not None:
        data = dataclasses.replace(data, image_size=image_size)
    if epochs is not None:
        train = dataclasses.replace(train, epochs=epochs)
    if batch_size is not None:
        train = dataclasses.replace(train, batch_size=batch_size)
    if run_name is not None:
        train = dataclasses.replace(train, run_name=run_name)
    if output_dir is not None:
        train = dataclasses.replace(train, output_dir=output_dir)
    name = run_name or config.run_name
    return RunConfig(
        run_name=name, description=config.description, data=data, model=config.model, train=train
    )


def smoke_override(config: RunConfig) -> RunConfig:
    """Shrink any configuration into a CPU smoke run.

    The smoke run uses generated images, a tiny ``SmallCNN``, one epoch and two
    optimisation steps. It never downloads data or pretrained weights.

    Args:
        config: Any valid configuration.

    Returns:
        A new configuration that finishes in seconds on a CPU.
    """
    data = dataclasses.replace(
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
        seed=config.data.seed,
    )
    model = dataclasses.replace(
        config.model,
        name="small_cnn",
        pretrained=False,
        freeze_backbone=False,
        unfreeze_layer4=False,
        dropout=0.1,
        base_channels=4,
        hidden=16,
    )
    train = dataclasses.replace(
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
    )
    return RunConfig(
        run_name="smoke",
        description="Synthetic CPU smoke run (no downloads).",
        data=data,
        model=model,
        train=train,
    )
