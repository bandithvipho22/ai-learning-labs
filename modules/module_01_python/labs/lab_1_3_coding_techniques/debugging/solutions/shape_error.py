"""Fixed script 4: check shapes before adding arrays.

Run it, then compare with ``broken/shape_error.py``.
"""

from __future__ import annotations

import numpy as np


def add_same_shape(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Add two arrays, explaining the shapes when they do not match.

    Raises:
        ValueError: If the shapes differ.
    """
    if a.shape != b.shape:
        raise ValueError(f"shapes do not match: {a.shape} versus {b.shape}")
    return a + b


def main() -> np.ndarray:
    """Run the demo and return the summed array."""
    brightness_a = np.array([118, 121, 97])
    brightness_b = np.array([110, 130, 99])
    result = add_same_shape(brightness_a, brightness_b)
    print("Shapes:", brightness_a.shape, brightness_b.shape)
    print(result)
    return result


if __name__ == "__main__":
    main()
