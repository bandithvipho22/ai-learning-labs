"""Fixed script 5: check that the file exists before reading it.

Run it, then compare with ``broken/file_not_found.py``.
"""

from __future__ import annotations

from pathlib import Path


def read_labels(path: str | Path) -> list[str]:
    """Read non-empty CSV lines from ``path``.

    Args:
        path: Labels file to read.

    Returns:
        File lines with surrounding whitespace removed.

    Raises:
        FileNotFoundError: If the file does not exist, with the resolved path.
    """
    labels_path = Path(path)
    if not labels_path.exists():
        raise FileNotFoundError(f"labels file not found: {labels_path.resolve()}")
    return [
        line.strip()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> list[str]:
    """Look for a labels file next to this script and handle a missing file."""
    candidate = Path(__file__).with_name("labels.csv")
    try:
        rows = read_labels(candidate)
    except FileNotFoundError as exc:
        print(f"Handled: {exc}")
        print("Create the file or fix the path; the program keeps running.")
        return []
    print(f"Read {len(rows)} label rows")
    return rows


if __name__ == "__main__":
    main()
