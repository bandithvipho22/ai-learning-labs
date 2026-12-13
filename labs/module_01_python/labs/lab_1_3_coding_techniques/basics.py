"""Lab 1.3 - the small Python toolkit used in every later module.

Run this file for a guided tour:

    python labs/lab_1_3_coding_techniques/basics.py
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean without using NumPy.

    Args:
        values: Non-empty sequence of numbers.

    Returns:
        The mean.

    Raises:
        ValueError: If the sequence is empty.
    """
    if not values:
        raise ValueError("mean() needs at least one value")
    return sum(values) / len(values)


def describe(values: Sequence[float], name: str = "data") -> dict[str, float | int]:
    """Print and return count, mean, minimum and maximum.

    Args:
        values: Numbers to describe.
        name: Label used in the printed line.

    Returns:
        Dictionary with ``count``, ``mean``, ``min`` and ``max``.
    """
    result: dict[str, float | int] = {
        "count": len(values),
        "mean": round(mean(values), 2),
        "min": min(values),
        "max": max(values),
    }
    print(
        f"{name}: n={result['count']}, mean={result['mean']}, "
        f"min={result['min']}, max={result['max']}"
    )
    return result


def rare_classes(counts: dict[str, int], threshold: int = 100) -> list[str]:
    """Return class names with fewer than ``threshold`` examples.

    Args:
        counts: Mapping of class name to count.
        threshold: Classes below this count are rare.

    Returns:
        Sorted list of rare class names.
    """
    return sorted(name for name, count in counts.items() if count < threshold)


def squares(limit: int) -> list[int]:
    """Return ``n * n`` for ``n`` in ``range(limit)`` using a comprehension."""
    return [number * number for number in range(limit)]


def flatten(rows: Iterable[Sequence[int]]) -> list[int]:
    """Flatten rows of numbers into one list with a nested comprehension."""
    return [value for row in rows for value in row]


@dataclass
class Counter:
    """The handbook example: data plus behaviour in one class."""

    n: int = 0

    def add(self, k: int = 1) -> int:
        """Add ``k`` to the counter and return the new value.

        Args:
            k: Amount to add.

        Returns:
            The new count.
        """
        self.n += k
        return self.n


def main() -> None:
    """Run the short demo shown in the lab README."""
    names = ["cat", "dog", "bird"]
    counts = {"cat": 520, "dog": 480, "bird": 90}
    total = 0
    for name in names:
        if counts[name] < 100:
            print(name, "is a rare class")
        total += counts[name]
    print("total images:", total)
    print("squares:", squares(5))
    print("flattened:", flatten([[1, 2], [3, 4]]))
    describe([118, 121, 97, 140], name="brightness")
    counter = Counter()
    counter.add()
    counter.add(5)
    print("counter:", counter.n)


if __name__ == "__main__":
    main()
