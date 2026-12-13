"""Fixed script 3: check the index before using it.

Run it, then compare with ``broken/index_error.py``.
"""

from __future__ import annotations

from collections.abc import Sequence


def item_at(items: Sequence[str], index: int) -> str:
    """Return ``items[index]`` with a clear error for a bad position.

    Raises:
        IndexError: If the index is outside the sequence.
    """
    if not 0 <= index < len(items):
        raise IndexError(f"index {index} is outside a list of {len(items)} items")
    return items[index]


def main() -> str:
    """Run the demo and return the last class name."""
    class_names = ["cat", "dog", "bird"]
    last = item_at(class_names, len(class_names) - 1)
    print("Last class:", last)
    return last


if __name__ == "__main__":
    main()
