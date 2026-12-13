"""Lab 2.2 - one neuron, by hand, then the activation functions.

The handbook example uses inputs ``[0.5, 0.8]``, weights ``[0.4, 0.9]`` and bias
``0.1``. The weighted sum is ``z = 1.02``; ReLU leaves it unchanged because it is
positive. The script prints the arithmetic and saves an activation plot.
"""

from __future__ import annotations

import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dlfund.numpy_nn import forward_neuron  # noqa: E402
from dlfund.viz import plot_activation_functions  # noqa: E402

INPUTS = [0.5, 0.8]
WEIGHTS = [0.4, 0.9]
BIAS = 0.1


def main() -> int:
    """Print the handbook neuron and save the activation figure."""
    result = forward_neuron(INPUTS, WEIGHTS, BIAS, activation="relu")
    print("Inputs :", INPUTS)
    print("Weights:", WEIGHTS)
    print("Bias   :", BIAS)
    print(f"Weighted sum z = {INPUTS[0]}*{WEIGHTS[0]} + {INPUTS[1]}*{WEIGHTS[1]} + {BIAS}")
    print(f"z = {result.weighted_sum:.4f}")
    print(f"ReLU(z) = {result.output:.4f}")

    negative = forward_neuron([-1.0, 2.0], [0.5, 0.0], -3.0, activation="relu")
    print(
        f"Second example z={negative.weighted_sum:.2f}, ReLU={negative.output:.2f} (clipped at 0)"
    )

    output = plot_activation_functions(MODULE_ROOT / "outputs" / "lab_2_2" / "activations.png")
    print("Activation figure:", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
