"""Deep-learning fundamentals: four tiny architectures, baselines and reusable utilities."""

from dlfund.architectures import (
    ArchitectureCompareConfig,
    ArchitectureCompareResult,
    run_architecture_comparison,
)
from dlfund.baselines import (
    classical_accuracies,
    classical_predictions,
    colour_histograms,
    compute_class_centroids,
    hog_like,
    nearest_centroid_accuracy,
    nearest_centroid_predict,
    per_class_accuracy,
)
from dlfund.count import (
    count_parameters,
    format_parameter_table,
    parameter_table,
    trace_shapes,
)
from dlfund.data import DATA_DIR, MODULE_ROOT, OUTPUTS_DIR, make_arrays, make_loaders
from dlfund.models import MODEL_NAMES, build_model
from dlfund.numpy_nn import NumpyMLP, ParityCheck, compare_numpy_and_torch, forward_neuron
from dlfund.train import TrainResult, evaluate, predict_labels, train_model

__all__ = [
    "DATA_DIR",
    "MODEL_NAMES",
    "MODULE_ROOT",
    "OUTPUTS_DIR",
    "ArchitectureCompareConfig",
    "ArchitectureCompareResult",
    "NumpyMLP",
    "ParityCheck",
    "TrainResult",
    "build_model",
    "classical_accuracies",
    "classical_predictions",
    "colour_histograms",
    "compare_numpy_and_torch",
    "compute_class_centroids",
    "count_parameters",
    "evaluate",
    "format_parameter_table",
    "forward_neuron",
    "hog_like",
    "make_arrays",
    "make_loaders",
    "nearest_centroid_accuracy",
    "nearest_centroid_predict",
    "parameter_table",
    "per_class_accuracy",
    "predict_labels",
    "run_architecture_comparison",
    "trace_shapes",
    "train_model",
]

__version__ = "1.1.0"
