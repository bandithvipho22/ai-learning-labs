"""Fixed script 2: convert the number to text with an f-string.

Run it, then compare with ``broken/type_error.py``.
"""

from __future__ import annotations


def label_message(count: int) -> str:
    """Return a readable count message."""
    return f"images found: {count}"


def main() -> str:
    """Run the demo and return the message."""
    message = label_message(12)
    print(message)
    return message


if __name__ == "__main__":
    main()
