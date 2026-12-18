"""Register the uv workspace environment as the ``ai-models-labs`` Jupyter kernel.

Installs into BOTH:
1. ``.venv/share/jupyter/kernels/`` (``--sys-prefix``), and
2. The user's Jupyter data directory (e.g. ``%APPDATA%/jupyter/kernels/ai-models-labs``)
   when writable, so VS Code, Antigravity IDE and global JupyterLab discover the
   CUDA-enabled ``labs/.venv`` kernel without being shadowed by a user ``python3``
   kernelspec.

Usage::

    uv run python scripts/register_kernel.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

KERNEL_NAME = "ai-models-labs"
DISPLAY_NAME = "Python 3 (ai-models-labs · CUDA)"


def _kernel_payload() -> dict[str, object]:
    return {
        "argv": [
            sys.executable,
            "-Xfrozen_modules=off",
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ],
        "display_name": DISPLAY_NAME,
        "language": "python",
        "metadata": {"debugger": True},
    }


def _user_kernels_root() -> Path | None:
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        return Path(appdata) / "jupyter" / "kernels" if appdata else None
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Jupyter" / "kernels"
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "jupyter" / "kernels"


def register_kernels() -> list[Path]:
    """Write workspace and user-level ``ai-models-labs`` kernelspecs."""
    written: list[Path] = []
    payload = json.dumps(_kernel_payload(), indent=2) + "\n"

    sys_root = Path(sys.prefix) / "share" / "jupyter" / "kernels"
    for name in ("python3", KERNEL_NAME):
        spec_file = sys_root / name / "kernel.json"
        spec_file.parent.mkdir(parents=True, exist_ok=True)
        spec_file.write_text(payload, encoding="utf-8")
        written.append(spec_file)

    user_root = _user_kernels_root()
    if user_root is not None:
        try:
            user_spec = user_root / KERNEL_NAME / "kernel.json"
            user_spec.parent.mkdir(parents=True, exist_ok=True)
            user_spec.write_text(payload, encoding="utf-8")
            written.append(user_spec)
        except OSError as exc:
            print(f"Note: skipped user-level kernel directory ({exc})")

    return written


def main() -> int:
    """Register the workspace kernelspecs and print verification info."""
    for path in register_kernels():
        print(f"Registered kernelspec: {path}")
    print(f"Python executable    : {sys.executable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
