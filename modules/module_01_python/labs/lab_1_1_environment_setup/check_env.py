"""Lab 1.1 - check that this machine can run the course labs.

The script reports one row per check with PASS, WARN or FAIL and a fix hint.
Exit codes:

* ``0`` - no FAIL rows (warnings are allowed).
* ``1`` - at least one FAIL row, or any WARN when ``--strict`` is used.

Run ``python labs/lab_1_1_environment_setup/check_env.py`` from the module
folder. Use ``--json`` for machine-readable output and ``--strict`` in CI.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from dataclasses import asdict, dataclass

MINIMUM_VERSIONS: dict[str, str] = {
    "numpy": "1.26",
    "pandas": "2.1",
    "matplotlib": "3.8",
    "scikit-learn": "1.3",
    "pillow": "10.0",
    "torch": "2.3",
    "torchvision": "0.18",
}
"""Packages the module expects, with the lowest tested version."""

FIX_HINTS: dict[str, str] = {
    "python": "Install Python 3.10 or newer from https://www.python.org/downloads/.",
    "venv": "Create and activate one: python -m venv .venv; .venv\\Scripts\\activate",
    "package": "Activate the environment, then pip install -r requirements.txt.",
    "upgrade": "Upgrade with: python -m pip install --upgrade <package>",
    "cuda": "Expected on a CPU laptop. Use --smoke; see docs/troubleshooting.md.",
    "mps": "Expected on non-Apple hardware. The labs fall back to CPU.",
    "gpu": "No action needed. Full training uses CPU; every lab has a smoke mode.",
}


@dataclass(frozen=True)
class Check:
    """One row in the environment report."""

    name: str
    status: str
    detail: str
    fix: str = ""


def _version_tuple(value: str) -> tuple[int, ...]:
    """Turn ``"2.15.0+cpu"`` into ``(2, 15, 0)`` for a simple comparison."""
    parts: list[int] = []
    for piece in value.split("+")[0].split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def installed_version(distribution: str) -> str | None:
    """Return the installed version of a distribution, or ``None``.

    Args:
        distribution: Distribution name such as ``"scikit-learn"``.

    Returns:
        Version string or ``None`` when the package is not installed.
    """
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_python() -> Check:
    """Check the interpreter version."""
    version = platform.python_version()
    ok = sys.version_info >= (3, 10)
    return Check(
        "Python",
        "PASS" if ok else "FAIL",
        f"{version} ({platform.python_implementation()})",
        "" if ok else FIX_HINTS["python"],
    )


def check_os() -> Check:
    """Report the operating system."""
    detail = f"{platform.system()} {platform.release()} ({platform.machine()})"
    return Check("Operating system", "PASS", detail)


def check_virtualenv() -> Check:
    """Check whether the interpreter runs inside a virtual environment."""
    active = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    detail = sys.prefix if active else "system Python (no .venv detected)"
    return Check(
        "Virtual environment",
        "PASS" if active else "WARN",
        detail,
        "" if active else FIX_HINTS["venv"],
    )


def check_packages() -> list[Check]:
    """Check the course packages and their minimum versions."""
    rows: list[Check] = []
    for name, minimum in MINIMUM_VERSIONS.items():
        found = installed_version(name)
        if found is None:
            rows.append(
                Check(
                    name,
                    "WARN",
                    "not installed",
                    f"{FIX_HINTS['package']} (package: {name})",
                )
            )
            continue
        if _version_tuple(found) < _version_tuple(minimum):
            rows.append(
                Check(
                    name,
                    "WARN",
                    f"{found} (expected >= {minimum})",
                    f"{FIX_HINTS['upgrade'].replace('<package>', name)}",
                )
            )
            continue
        rows.append(Check(name, "PASS", found))
    return rows


def check_torch_runtime() -> list[Check]:
    """Report CUDA, MPS and the selected device."""
    try:
        import torch
    except ImportError:
        return [
            Check("CUDA", "FAIL", "PyTorch is not installed", FIX_HINTS["package"]),
            Check("Apple MPS", "WARN", "PyTorch is not installed", FIX_HINTS["package"]),
            Check("GPU", "WARN", "unknown", FIX_HINTS["package"]),
        ]

    rows: list[Check] = []
    cuda = torch.cuda.is_available()
    rows.append(
        Check(
            "CUDA",
            "PASS" if cuda else "WARN",
            (f"available, build {torch.version.cuda}") if cuda else "not available",
            "" if cuda else FIX_HINTS["cuda"],
        )
    )

    mps_backend = getattr(torch.backends, "mps", None)
    mps = bool(mps_backend and mps_backend.is_available())
    rows.append(
        Check(
            "Apple MPS",
            "PASS" if mps else "WARN",
            "available" if mps else "not available",
            "" if mps else FIX_HINTS["mps"],
        )
    )

    if cuda:
        props = torch.cuda.get_device_properties(0)
        memory = props.total_memory / (1024**3)
        rows.append(Check("GPU", "PASS", f"{props.name}, {memory:.1f} GB total memory"))
    elif mps:
        rows.append(Check("GPU", "PASS", "Apple GPU through MPS"))
    else:
        rows.append(
            Check(
                "GPU",
                "WARN",
                "none visible; CPU mode is fully supported",
                FIX_HINTS["gpu"],
            )
        )
    return rows


def collect_checks() -> list[Check]:
    """Run every check in display order.

    Returns:
        List of :class:`Check` rows.
    """
    rows = [check_python(), check_os(), check_virtualenv()]
    rows.extend(check_packages())
    rows.extend(check_torch_runtime())
    return rows


def worst_status(rows: list[Check]) -> str:
    """Return the most serious status in the report ("PASS", "WARN" or "FAIL")."""
    statuses = {row.status for row in rows}
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def render_table(rows: list[Check]) -> str:
    """Render checks as a fixed-width text table.

    Args:
        rows: Checks to display.

    Returns:
        Table with a header and one line per check.
    """
    headers = ("Check", "Result", "Detail", "Fix hint")
    body = [(row.name, row.status, row.detail, row.fix or "-") for row in rows]
    widths = [len(head) for head in headers]
    for line in body:
        widths = [max(width, len(value)) for width, value in zip(widths, line, strict=True)]

    def format_line(values: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(values, widths, strict=True))

    rule = "  ".join("-" * width for width in widths)
    lines = [format_line(headers), rule]
    lines.extend(format_line(line) for line in body)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the environment check.

    Args:
        argv: Optional argument list, mainly for tests.

    Returns:
        ``0`` when no FAIL was found, otherwise ``1``. With ``--strict`` any
        WARN also returns ``1``.
    """
    parser = argparse.ArgumentParser(description="Check the Python and GPU environment.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table.")
    parser.add_argument("--strict", action="store_true", help="Treat WARN as a failure.")
    args = parser.parse_args(argv)

    rows = collect_checks()
    status = worst_status(rows)
    if args.json:
        print(json.dumps({"status": status, "checks": [asdict(row) for row in rows]}, indent=2))
    else:
        print("AI Models with Python - environment check")
        print(render_table(rows))
        print()
        counts = {
            name: sum(row.status == name for row in rows) for name in ("PASS", "WARN", "FAIL")
        }
        print(
            f"Result: {status}  (PASS {counts['PASS']}, WARN {counts['WARN']}, FAIL {counts['FAIL']})"
        )
        print("Warnings are normal on a CPU laptop. Fix hints are in the last column.")

    if status == "FAIL":
        return 1
    if args.strict and status == "WARN":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
