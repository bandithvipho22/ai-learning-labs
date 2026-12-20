"""Reusable CNN training tools for Module 6."""

from cnnlab.config import (
    ConfigError,
    DataConfig,
    ModelConfig,
    RunConfig,
    TrainConfig,
    load_config,
    parse_config,
    smoke_override,
    with_overrides,
)
from cnnlab.models import SmallCNN, build_model, count_parameters, count_trainable_parameters

__all__ = [
    "ConfigError",
    "DataConfig",
    "ModelConfig",
    "RunConfig",
    "SmallCNN",
    "TrainConfig",
    "build_model",
    "count_parameters",
    "count_trainable_parameters",
    "load_config",
    "parse_config",
    "smoke_override",
    "with_overrides",
]

__version__ = "1.0.0"
