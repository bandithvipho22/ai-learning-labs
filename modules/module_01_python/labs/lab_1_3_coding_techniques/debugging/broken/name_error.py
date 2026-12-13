"""Broken script 1: the variable name does not exist.

Symptom: NameError: name 'total_images' is not defined.
The function creates ``total`` but never assigns or returns it as
``total_images``.
"""


def count_images() -> int:
    counts = {"cat": 4, "dog": 6, "bird": 2}
    total = sum(counts.values())
    return total


print("Counting images...")
print("Total images:", total_images)
