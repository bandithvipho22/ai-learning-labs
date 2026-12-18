"""Lab 2.3 CLI - compare MLP, CNN, GRU and tiny ViT on the same split.

Thin wrapper around ``dlfund.cli compare`` so the lab folder is runnable on its own:

    uv run python labs/lab_2_3_architectures_tour/compare_architectures.py --smoke
    uv run python labs/lab_2_3_architectures_tour/compare_architectures.py --epochs 3
"""

from __future__ import annotations

import sys

from dlfund.cli import main as cli_main


def main(argv: list[str] | None = None) -> int:
    """Forward all arguments to ``dlfund.cli compare``."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    return cli_main(["compare", *arguments])


if __name__ == "__main__":
    raise SystemExit(main())
