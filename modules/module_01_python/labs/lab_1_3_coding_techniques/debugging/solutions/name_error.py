"""Fixed script 1: return the value and use the same name.

Run it, then compare with ``broken/name_error.py``.
"""

from __future__ import annotations


def total_images(counts: dict[str, int]) -> int:
    """Return the total number of images in a label-to-count mapping."""
    return sum(counts.values())


def main() -> int:
    """Run the demo and return the total."""
    counts = {"cat": 4, "dog": 6, "bird": 2}
    total = total_images(counts)
    print("Total images:", total)
    return total


if __name__ == "__main__":
    main()
