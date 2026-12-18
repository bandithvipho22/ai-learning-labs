"""Shared helpers for the AI Models with Python labs.

The package is import-safe without PyTorch. Functions that need torch import it
lazily so that documentation tools and lightweight tests still work.
"""

from labkit.batch import auto_batch_size, gradient_accumulation_steps
from labkit.data import (
    imagefolder_counts,
    make_synthetic_image,
    make_synthetic_imagefolder,
    prepare_cifar10,
    prepare_pets_mini,
    sha256_file,
)
from labkit.device import describe_hardware, format_hardware, get_device
from labkit.experiment import ExperimentRun, latest_run, list_runs, load_run, runs_table
from labkit.gpu_memory import (
    log_gpu_memory,
    peak_memory_gb,
    reset_peak_memory,
    simulate_memory_limit,
)
from labkit.io import load_yaml, save_json, write_run_summary
from labkit.precision import PRECISIONS, Precision, resolve_precision
from labkit.seed import set_seed

__all__ = [
    "PRECISIONS",
    "ExperimentRun",
    "Precision",
    "auto_batch_size",
    "describe_hardware",
    "format_hardware",
    "get_device",
    "gradient_accumulation_steps",
    "imagefolder_counts",
    "latest_run",
    "list_runs",
    "load_run",
    "load_yaml",
    "log_gpu_memory",
    "make_synthetic_image",
    "make_synthetic_imagefolder",
    "peak_memory_gb",
    "prepare_cifar10",
    "prepare_pets_mini",
    "reset_peak_memory",
    "resolve_precision",
    "runs_table",
    "save_json",
    "set_seed",
    "sha256_file",
    "simulate_memory_limit",
    "write_run_summary",
]

__version__ = "1.0.0"
