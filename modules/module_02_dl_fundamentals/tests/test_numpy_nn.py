"""Known-value tests for the NumPy neuron and the NumPy-versus-PyTorch check."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from dlfund.numpy_nn import (
    NumpyMLP,
    forward_neuron,
    identity,
    relu,
    sigmoid,
    softmax,
    tanh,
)


def test_handbook_neuron_is_1_point_02() -> None:
    result = forward_neuron([0.5, 0.8], [0.4, 0.9], 0.1, activation="relu")
    assert result.weighted_sum == pytest.approx(1.02)
    assert result.output == pytest.approx(1.02)


def test_relu_clips_negative_values() -> None:
    result = forward_neuron([1.0, 2.0], [0.5, -0.25], 0.1, activation="relu")
    assert result.weighted_sum == pytest.approx(0.1)
    assert result.output == pytest.approx(0.1)
    assert relu(np.array([-2.0, 0.0, 3.0])).tolist() == [0.0, 0.0, 3.0]


def test_activation_ranges() -> None:
    x = np.array([-2.0, 0.0, 2.0])
    assert sigmoid(x).min() > 0 and sigmoid(x).max() < 1
    assert np.allclose(tanh(x), np.tanh(x))
    assert identity(x) is x


def test_softmax_sums_to_one() -> None:
    scores = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    probabilities = softmax(scores)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert probabilities[0, 2] > probabilities[0, 0]


def test_neuron_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="must match"):
        forward_neuron([1.0], [1.0, 2.0], 0.0)
    with pytest.raises(ValueError, match="unknown activation"):
        forward_neuron([1.0], [1.0], 0.0, activation="mystery")


def test_numpy_forward_matches_torch_with_copied_weights() -> None:
    network = NumpyMLP(sizes=(6, 10, 8, 4), seed=3)
    x = np.random.default_rng(1).normal(size=(5, 6))
    numpy_output = network.forward(x)

    model = network.to_torch()
    model.eval()
    with torch.inference_mode():
        torch_output = model(torch.from_numpy(x).float()).numpy()
    assert np.allclose(numpy_output, torch_output, atol=1e-5)


def test_numpy_mlp_validation() -> None:
    with pytest.raises(ValueError, match="at least"):
        NumpyMLP(sizes=(3,))
    with pytest.raises(ValueError, match="unknown activation"):
        NumpyMLP(sizes=(3, 2), activation="mystery")
