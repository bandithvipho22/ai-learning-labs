"""Deep-learning fundamentals: four tiny architectures, baselines and reusable labs."""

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
from dlfund.components import (
    HANDBOOK_BIAS,
    HANDBOOK_INPUTS,
    HANDBOOK_WEIGHTS,
    NetworkLabConfig,
    NetworkLabResult,
    ParityCheck,
    compare_numpy_and_torch,
    run_network_demo,
    run_neuron_demo,
)
from dlfund.count import trace_shapes
from dlfund.data import CONFIGS_DIR, DATA_DIR, MODULE_ROOT, OUTPUTS_DIR
from dlfund.models import MODEL_NAMES, build_model
from dlfund.numpy_nn import NumpyMLP, forward_neuron
from dlfund.three_ways import (
    ThreeWaysConfig,
    ThreeWaysResult,
    load_three_ways_config,
    run_three_ways,
    write_findings,
)

__all__ = [
    "CONFIGS_DIR",
    "DATA_DIR",
    "HANDBOOK_BIAS",
    "HANDBOOK_INPUTS",
    "HANDBOOK_WEIGHTS",
    "MODEL_NAMES",
    "MODULE_ROOT",
    "OUTPUTS_DIR",
    "ArchitectureCompareConfig",
    "ArchitectureCompareResult",
    "NetworkLabConfig",
    "NetworkLabResult",
    "NumpyMLP",
    "ParityCheck",
    "ThreeWaysConfig",
    "ThreeWaysResult",
    "build_model",
    "classical_accuracies",
    "classical_predictions",
    "colour_histograms",
    "compare_numpy_and_torch",
    "compute_class_centroids",
    "forward_neuron",
    "hog_like",
    "load_three_ways_config",
    "nearest_centroid_accuracy",
    "nearest_centroid_predict",
    "per_class_accuracy",
    "run_architecture_comparison",
    "run_network_demo",
    "run_neuron_demo",
    "run_three_ways",
    "trace_shapes",
    "write_findings",
]

__version__ = "1.1.0"
