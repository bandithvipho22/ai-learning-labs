"""Neural-network pieces in plain NumPy, before PyTorch does the bookkeeping.

The point is to see the arithmetic: weighted sum, bias, activation, matrix
multiply per layer. :class:`NumpyMLP` can export the same weights to an
equivalent ``torch.nn.Sequential`` so a test can prove the two forward passes
agree.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from torch import nn


def identity(x: np.ndarray) -> np.ndarray:
    """Return the input unchanged."""
    return x


def relu(x: np.ndarray) -> np.ndarray:
    """Return ``max(0, x)`` element-wise."""
    return np.maximum(0.0, x)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Return the logistic sigmoid, computed without overflow."""
    clipped = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def tanh(x: np.ndarray) -> np.ndarray:
    """Return the hyperbolic tangent element-wise."""
    return np.tanh(x)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Return a numerically stable softmax along ``axis``."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=axis, keepdims=True)


ACTIVATIONS: dict[str, Any] = {
    "identity": identity,
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
}
"""Activation functions that can be selected by name."""


@dataclass(frozen=True)
class NeuronResult:
    """Result of one neuron's forward pass.

    Attributes:
        weighted_sum: ``x @ w + b`` before the activation.
        output: Value after the activation.
    """

    weighted_sum: float
    output: float


def forward_neuron(
    inputs: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    bias: float,
    activation: str = "relu",
) -> NeuronResult:
    """Run one neuron: weighted sum plus bias, then an activation.

    The handbook example is ``inputs=[0.5, 0.8]``, ``weights=[0.4, 0.9]``,
    ``bias=0.1``, which gives ``z = 1.02`` and ReLU output ``1.02``.

    Args:
        inputs: Input values.
        weights: One weight per input.
        bias: Additive bias.
        activation: Key in :data:`ACTIVATIONS`.

    Returns:
        The pre-activation sum and the activated output.

    Raises:
        ValueError: If lengths differ or the activation name is unknown.
    """
    x = np.asarray(inputs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.shape != w.shape:
        raise ValueError(f"inputs and weights must match: {x.shape} versus {w.shape}")
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}")
    z = float(x @ w + bias)
    a = float(ACTIVATIONS[activation](np.asarray([z]))[0])
    return NeuronResult(weighted_sum=z, output=a)


class NumpyMLP:
    """A fully connected network with ReLU hidden layers, in NumPy.

    Args:
        sizes: Layer widths, for example ``(4, 6, 6, 3)`` for two hidden layers.
        seed: Initialisation seed.
        activation: Activation applied after every layer except the last.

    Raises:
        ValueError: If fewer than two layer sizes are given.
    """

    def __init__(
        self,
        sizes: Sequence[int] = (32 * 32 * 3, 64, 64, 5),
        seed: int = 0,
        activation: str = "relu",
    ) -> None:
        if len(sizes) < 2:
            raise ValueError("need at least an input and an output layer")
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}")
        self.sizes = tuple(int(size) for size in sizes)
        self.activation = activation
        rng = np.random.default_rng(seed)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(self.sizes[:-1], self.sizes[1:], strict=True):
            scale = np.sqrt(2.0 / fan_in)
            self.weights.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out, dtype=np.float64))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run a batch through the network.

        Args:
            x: Array with shape ``(batch, features)``.

        Returns:
            Output array with shape ``(batch, output_features)``.
        """
        hidden = np.asarray(x, dtype=np.float64)
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            hidden = hidden @ weight + bias
            if index < len(self.weights) - 1:
                hidden = ACTIVATIONS[self.activation](hidden)
        return hidden

    def to_torch(self) -> nn.Sequential:
        """Export an equivalent ``torch.nn.Sequential`` with copied weights.

        Returns:
            A module in evaluation-ready form (it still needs ``model.eval()``).
        """
        import torch

        layers: list[nn.Module] = []
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases, strict=True)):
            linear = nn.Linear(weight.shape[0], weight.shape[1])
            with torch.no_grad():
                linear.weight.copy_(torch.from_numpy(weight.T).float())
                linear.bias.copy_(torch.from_numpy(bias).float())
            layers.append(linear)
            if index < len(self.weights) - 1:
                layers.append(self._torch_activation())
        return nn.Sequential(*layers)

    def _torch_activation(self) -> nn.Module:
        """Return the PyTorch module matching the chosen activation."""
        mapping = {
            "identity": nn.Identity,
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
        }
        return mapping[self.activation]()


@dataclass(frozen=True)
class ParityCheck:
    """Comparison of a NumPy MLP forward pass against the equivalent PyTorch module."""

    sizes: tuple[int, ...]
    inputs: np.ndarray
    numpy_output: np.ndarray
    torch_output: np.ndarray
    max_abs_diff: float

    @property
    def agrees(self) -> bool:
        """Return true when the outputs match within float32 precision."""
        return self.max_abs_diff < 1e-5


def compare_numpy_and_torch(
    sizes: tuple[int, ...] = (4, 6, 6, 3),
    seed: int = 7,
    activation: str = "relu",
) -> ParityCheck:
    """Run one batch through :class:`NumpyMLP` and its copied ``nn.Sequential`` twin."""
    import torch

    network = NumpyMLP(sizes=sizes, activation=activation, seed=seed)
    rng = np.random.default_rng(seed + 1)
    inputs = (
        np.array(
            [
                [0.2, -0.4, 0.7, 1.0],
                [-1.0, 0.5, 0.0, 0.3],
            ],
            dtype=np.float64,
        )
        if sizes[0] == 4
        else rng.standard_normal((2, sizes[0]))
    )
    numpy_output = network.forward(inputs)
    torch_model = network.to_torch()
    torch_model.eval()
    with torch.inference_mode():
        torch_output = torch_model(torch.from_numpy(inputs).float()).numpy()
    diff = float(np.max(np.abs(numpy_output - torch_output)))
    return ParityCheck(
        sizes=tuple(sizes),
        inputs=inputs,
        numpy_output=numpy_output,
        torch_output=torch_output,
        max_abs_diff=diff,
    )
