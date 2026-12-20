"""One call at the top of every lab notebook.

``setup_notebook()`` configures inline plots, applies the shared figure style,
verifies that the active Jupyter kernel has the workspace's dependencies
(catching wrong-kernel mistakes in Cell 1 instead of five cells later), seeds
every RNG, picks the compute device and prints a hardware banner.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

REQUIRED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("PIL", "pillow"),
    ("yaml", "PyYAML"),
    ("sklearn", "scikit-learn"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
)


def verify_kernel_environment() -> list[str]:
    """Check that all core course libraries are importable in the active kernel.

    Returns:
        Empty list when healthy; list of missing package names otherwise.
    """
    return [
        pip_name
        for import_name, pip_name in REQUIRED_IMPORTS
        if importlib.util.find_spec(import_name) is None
    ]


def module_root() -> Path:
    """Return the module folder that owns the calling notebook.

    The Jupyter kernel runs from the notebook's folder, so this walks up from the
    current directory until it finds a folder with both a ``pyproject.toml`` and a
    ``labs/`` subfolder (the module layout). If no such folder is found it returns
    the current directory unchanged.
    """
    folder = Path.cwd().resolve()
    for candidate in (folder, *folder.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "labs").is_dir():
            return candidate
    return folder


def setup_notebook(
    seed: int = 42,
    device: str | None = None,
    quiet: bool = False,
    strict_env: bool = True,
) -> Any:
    """Prepare and verify a Jupyter session for a lab.

    Args:
        seed: Seed for Python, NumPy and PyTorch.
        device: ``"cuda"``, ``"cpu"``, ``"mps"`` or ``None``/``"auto"`` for the
            best available device.
        quiet: Skip the hardware banner.
        strict_env: Raise a clear error in Cell 1 if the user accidentally
            selected a different project's kernel that lacks course packages.

    Returns:
        The selected ``torch.device``.
    """
    missing = verify_kernel_environment()
    if missing and strict_env:
        labs_venv = Path(__file__).resolve().parents[3] / ".venv" / "Scripts" / "python.exe"
        raise RuntimeError(
            f"Wrong Jupyter kernel selected!\n"
            f"  Active Python : {sys.executable}\n"
            f"  Missing pkgs  : {', '.join(missing)}\n"
            f"  Expected env  : {labs_venv}\n\n"
            "Fix: In the top-right kernel picker of JupyterLab / VS Code, switch the kernel to:\n"
            "  'Python 3 (ai-models-labs · CUDA)' (or select labs/.venv/Scripts/python.exe),\n"
            "then restart and run all cells."
        )

    try:  # Inline figures; harmless when not inside IPython.
        from IPython import get_ipython

        shell = get_ipython()
        if shell is not None:
            shell.run_line_magic("matplotlib", "inline")
    except ImportError:  # pragma: no cover - IPython always present in notebooks
        pass

    from labkit.device import describe_hardware, format_hardware, get_device
    from labkit.plotting import set_style
    from labkit.seed import set_seed

    set_style()
    set_seed(seed)
    selected = get_device(None if device in (None, "auto") else device)
    if not quiet:
        info = describe_hardware()
        info["device"] = str(selected)
        print(f"Executable   : {sys.executable}")
        print(format_hardware(info))
        print(f"Seed         : {seed}")
        if info["torch"] and "+cpu" in str(info["torch"]) and Path(sys.prefix).name != ".venv":
            print(
                "\nNOTE: Active kernel is a global CPU-only PyTorch build. "
                "Select 'Python 3 (ai-models-labs · CUDA)' to use your NVIDIA GPU."
            )
    return selected
