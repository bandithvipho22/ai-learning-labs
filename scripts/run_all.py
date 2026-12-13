#!/usr/bin/env python
"""Run a Makefile target across every module.

Examples:

    python scripts/run_all.py --target test
    python scripts/run_all.py --target lint --continue-on-error

GNU Make is optional on Windows. When ``make`` is missing, this script reads the
target recipe from each module's Makefile, replaces ``$(PY)`` with the current
interpreter and runs the plain Python commands. That is the same fallback the
READMEs describe for learners.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted((ROOT / "modules").glob("module_*"))


def _recipe(module: Path, target: str) -> tuple[list[str], dict[str, str]]:
    """Return recipe lines and Makefile variables for a target."""
    makefile = module / "Makefile"
    if not makefile.exists():
        return [], {}
    lines = makefile.read_text(encoding="utf-8").splitlines()
    variables: dict[str, str] = {}
    recipe: list[str] = []
    collecting = False
    for line in lines:
        if not collecting:
            match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*[?:]?=\s*(.*)$", line)
            if match:
                variables[match.group(1)] = match.group(2).strip()
            if line.startswith(f"{target}:"):
                collecting = True
                rest = line.split(":", 1)[1].strip()
                if rest and rest != target:
                    # A target that only aliases another target (smoke: all-smoke).
                    recipe.append(f"__alias__:{rest}")
            continue
        if line.startswith("\t"):
            recipe.append(line.lstrip("\t"))
        elif line.strip() and not line.startswith("#"):
            break
    return recipe, variables


def _expand(command: str, variables: dict[str, str]) -> str:
    """Expand simple ``$(NAME)`` references without invoking make."""
    pattern = re.compile(r"\$\(([A-Za-z_][A-Za-z0-9_]*)\)")

    def replace(match: re.Match[str]) -> str:
        return variables.get(match.group(1), match.group(0))

    previous = None
    while previous != command:
        previous = command
        command = pattern.sub(replace, command)
    return command


def _run_module(module: Path, target: str, use_make: bool) -> int:
    if use_make:
        return subprocess.run(["make", target], cwd=module, check=False).returncode

    recipe, variables = _recipe(module, target)
    if not recipe:
        print(f"  no '{target}' recipe found in {module.name}/Makefile")
        return 1
    if len(recipe) == 1 and recipe[0].startswith("__alias__:"):
        alias = _expand(recipe[0].split(":", 1)[1], variables)
        return _run_module(module, alias, use_make=False)

    for command in recipe:
        command = _expand(command, variables)
        command = command.replace("$(PY)", sys.executable)
        command = command.replace("${PY}", sys.executable)
        print(f"  $ {command}")
        result = subprocess.run(command, cwd=module, shell=True, check=False)
        if result.returncode != 0:
            return result.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="Makefile target to run")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Run every module and report all failures instead of stopping at the first.",
    )
    args = parser.parse_args()

    use_make = shutil.which("make") is not None
    print(f"Using {'make' if use_make else 'Makefile recipe fallback (no make on PATH)'}")

    failures: list[str] = []
    for module in MODULES:
        print(f"\n=== {module.name}: {args.target} ===")
        code = _run_module(module, args.target, use_make)
        if code != 0:
            failures.append(module.name)
            print(f"FAIL {module.name}")
            if not args.continue_on_error:
                break
        else:
            print(f"PASS {module.name}")

    if failures:
        print("\nFailed modules: " + ", ".join(failures))
        return 1
    print("\nAll modules passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
