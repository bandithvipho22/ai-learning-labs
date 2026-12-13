"""Lab 2.3 - compare MLP, CNN, GRU and tiny ViT on the same split.

This is a thin wrapper around the package CLI so the lab folder is runnable on
its own:

    python labs/lab_2_3_architectures_tour/compare_architectures.py --smoke
    python labs/lab_2_3_architectures_tour/compare_architectures.py --epochs 3

The full run trains four tiny models for three epochs and writes a table, a
chart and ``when-to-use-what.md`` under ``outputs/lab_2_3/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dlfund.cli import main as cli_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Forward all arguments to ``dlfund.cli compare``."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["compare", *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
