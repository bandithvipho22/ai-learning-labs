"""Reusable CNN training tools for Module 6 of AI Models with Python.

The package covers configuration, data loading, model factories, a training
engine, hyperparameter search and figures. Public entry points are re-exported
here for convenient lab imports.
"""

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
