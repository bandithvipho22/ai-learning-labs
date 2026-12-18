"""Lab 2.2 CLI (Part 1) - one neuron by hand, then activation functions."""

from __future__ import annotations

import argparse

from dlfund.components import (
    HANDBOOK_BIAS,
    HANDBOOK_INPUTS,
    HANDBOOK_WEIGHTS,
    run_neuron_demo,
)

INPUTS = list(HANDBOOK_INPUTS)
WEIGHTS = list(HANDBOOK_WEIGHTS)
BIAS = HANDBOOK_BIAS


def main(argv: list[str] | None = None) -> int:
    """Print the handbook neuron arithmetic and save the activation figure."""
    parser = argparse.ArgumentParser(
        description="Handbook single-neuron check and activation plot."
    )
    parser.add_argument("--out", default=None, help="Explicit output directory.")
    args = parser.parse_args(argv)

    result, negative, figure = run_neuron_demo(out_dir=args.out)
    print("Inputs :", INPUTS)
    print("Weights:", WEIGHTS)
    print("Bias   :", BIAS)
    print(f"Weighted sum z = {INPUTS[0]}*{WEIGHTS[0]} + {INPUTS[1]}*{WEIGHTS[1]} + {BIAS}")
    print(f"z = {result.weighted_sum:.4f}")
    print(f"ReLU(z) = {result.output:.4f}")
    print(
        f"Second example z={negative.weighted_sum:.2f}, ReLU={negative.output:.2f} (clipped at 0)"
    )
    print("Activation figure:", figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
