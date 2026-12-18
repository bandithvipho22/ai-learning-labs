#!/usr/bin/env python
"""Audit repository hygiene before a release.

This script is deliberately dependency-free (standard library only) so it runs
in any fresh clone. It checks the rules a learner would notice: no huge files,
no notebook outputs, no leftover TODOs outside the student template, every
module has the promised folders, and relative Markdown links resolve.

Run from the repository root:

    python scripts/audit_repo.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    "course-materials",
    "outputs",
    "data",
}
MAX_FILE_BYTES = 5 * 1024 * 1024
MODULE_NAMES = [
    "module_01_python",
    "module_02_dl_fundamentals",
    "module_03_dl_workflow",
    "module_04_image_data",
    "module_05_statistics",
    "module_06_cnn_transfer_learning",
    "module_07_evaluation",
    "module_08_responsible_ai",
    "module_09_deployment",
    "module_10_capstone",
]
REQUIRED_MODULE_ENTRIES = [
    "README.md",
    "pyproject.toml",
    "Makefile",
    "configs",
    "src",
    "tests",
    "labs",
    "docs/DATA.md",
]


def iter_files() -> list[Path]:
    """Return repository files, skipping generated and third-party folders."""
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        files.append(path)
    return files


def check_large_files() -> list[str]:
    problems = []
    for path in iter_files():
        size = path.stat().st_size
        if size > MAX_FILE_BYTES and path.suffix.lower() not in {".pdf"}:
            problems.append(f"{path.relative_to(ROOT)} is {size / 1024 / 1024:.1f} MB (limit 5 MB)")
    return problems


def check_notebooks() -> list[str]:
    problems = []
    for path in ROOT.rglob("*.ipynb"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        try:
            notebook = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            problems.append(f"{path.relative_to(ROOT)}: invalid notebook JSON ({exc})")
            continue
        for index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            if cell.get("outputs"):
                problems.append(f"{path.relative_to(ROOT)} cell {index + 1}: outputs not cleared")
            if cell.get("execution_count") is not None:
                problems.append(
                    f"{path.relative_to(ROOT)} cell {index + 1}: execution_count not cleared"
                )
    return problems


def check_todos() -> list[str]:
    problems = []
    pattern = re.compile(r"\bTODO\b|\bFIXME\b")
    # These files talk *about* placeholders (verification, contributor rules) or
    # are allowed to contain them (the student template).
    allowed = {
        "audit_repo.py",
        "GUIDE.md",
        "CONTRIBUTING.md",
        "LAB_WALKTHROUGH.md",
        "verify_submission.py",
        "PROJECT_CHECKLIST.md",
    }
    for path in iter_files():
        if path.suffix.lower() not in {".py", ".md", ".yaml", ".yml"}:
            continue
        if "student_template" in path.parts or path.name in allowed:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                problems.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:100]}")
    return problems


def check_modules() -> list[str]:
    problems = []
    for name in MODULE_NAMES:
        folder = ROOT / "labs" / name
        if not folder.is_dir():
            problems.append(f"missing module folder: labs/{name}")
            continue
        if name == "module_10_capstone":
            # The capstone contains two complete projects instead of module-level
            # labs, so its required shape is different.
            for entry in (
                "README.md",
                "Makefile",
                "reference_project",
                "student_template",
            ):
                if not (folder / entry).exists():
                    problems.append(f"labs/{name}: missing {entry}")
            for entry in (
                "README.md",
                "pyproject.toml",
                "src",
                "tests",
                "app",
                "configs",
                "reports",
            ):
                if not (folder / "reference_project" / entry).exists():
                    problems.append(f"labs/{name}/reference_project: missing {entry}")
            continue
        for entry in REQUIRED_MODULE_ENTRIES:
            if not (folder / entry).exists():
                problems.append(f"labs/{name}: missing {entry}")
        labs = list((folder / "labs").glob("lab_*/README.md")) if (folder / "labs").is_dir() else []
        if not labs:
            problems.append(f"labs/{name}: no lab README files")
    return problems


def check_links() -> list[str]:
    problems = []
    pattern = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for path in ROOT.rglob("*.md"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        for target in pattern.findall(text):
            target = target.strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = target.split("#", 1)[0]
            if not target:
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                problems.append(f"{path.relative_to(ROOT)}: broken link -> {target}")
    return problems


def main() -> int:
    checks = {
        "large files": check_large_files(),
        "notebook outputs": check_notebooks(),
        "leftover TODOs": check_todos(),
        "module structure": check_modules(),
        "relative links": check_links(),
    }
    failed = False
    for name, problems in checks.items():
        status = "PASS" if not problems else f"FAIL ({len(problems)})"
        print(f"{name:20s} {status}")
        for problem in problems[:30]:
            print(f"  - {problem}")
        if len(problems) > 30:
            print(f"  ... and {len(problems) - 30} more")
        failed = failed or bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
