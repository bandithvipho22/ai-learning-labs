"""Broken script 4: arrays with different shapes.

Symptom: ValueError: operands could not be broadcast together with shapes (3,) (4,).
Print both ``.shape`` values before adding arrays.
"""

import numpy as np

brightness_a = np.array([118, 121, 97])
brightness_b = np.array([110, 130, 99, 140])
print("Shapes:", brightness_a.shape, brightness_b.shape)
print(brightness_a + brightness_b)
