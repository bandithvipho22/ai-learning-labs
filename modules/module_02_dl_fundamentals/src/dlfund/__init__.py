"""Deep-learning fundamentals: four tiny architectures and a NumPy neuron."""

from dlfund.models import MODEL_NAMES, build_model
from dlfund.numpy_nn import NumpyMLP, forward_neuron

__all__ = ["MODEL_NAMES", "NumpyMLP", "build_model", "forward_neuron"]

__version__ = "1.0.0"
