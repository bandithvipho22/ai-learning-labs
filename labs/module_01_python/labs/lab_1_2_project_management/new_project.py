"""Lab 1.2 - scaffold a small, standard AI project folder.

The scaffold is deliberately boring: the same six folders and three starter
files every time. It never downloads anything and it does not touch Git unless
you ask for it with ``--git-init``.

Examples::

    python labs/lab_1_2_project_management/new_project.py --dest image-classifier
    python labs/lab_1_2_project_management/new_project.py --dest demo --dry-run
    python labs/lab_1_2_project_management/new_project.py --dest demo --force
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

FOLDERS: tuple[str, ...] = (
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "models",
    "tests",
)
"""Folders every project starts with."""

README_TEMPLATE = """# {name}

One or two sentences: what this project does and for whom.

## Install

```bash
uv sync
uv run python src/train.py
```

## Run

```bash
uv run python src/train.py
```

## Data

Where the data comes from, its licence, and any privacy limits.

## Results

| Date | Model | Validation accuracy | Notes |
|---|---|---|---|
| YYYY-MM-DD | baseline | 0.00 | first honest number |

## Layout

- `data/raw/` - original data, never edited
- `data/processed/` - cleaned copies
- `notebooks/` - exploration
- `src/` - reusable code
- `models/` - saved weights, ignored by Git
- `tests/` - fast checks
"""

GITIGNORE_TEMPLATE = """.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
data/raw/
data/processed/
models/*.pt
models/*.pth
outputs/
.ipynb_checkpoints/
.env
"""

PYPROJECT_TEMPLATE = """[project]
name = "{name}"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "numpy>=1.26",
    "pandas>=2.1",
    "matplotlib>=3.8",
    "scikit-learn>=1.3",
    "pillow>=10.0",
    "torch>=2.3",
    "torchvision>=0.18",
]
"""


@dataclass(frozen=True)
class Action:
    """One planned scaffold action."""

    path: str
    kind: str


def _targets(dest: Path) -> list[tuple[Path, str, str | None]]:
    """Return ``(path, kind, content)`` tuples for the full scaffold."""
    items: list[tuple[Path, str, str | None]] = []
    for folder in FOLDERS:
        items.append((dest / folder, "folder", None))
    items.extend(
        [
            (dest / "README.md", "file", README_TEMPLATE.format(name=dest.name)),
            (dest / ".gitignore", "file", GITIGNORE_TEMPLATE),
            (dest / "pyproject.toml", "file", PYPROJECT_TEMPLATE.format(name=dest.name)),
            (dest / "src" / "__init__.py", "file", '"""Project source package."""\n'),
            (
                dest / "tests" / "test_smoke.py",
                "file",
                "def test_project_imports():\n    import src\n\n    assert src is not None\n",
            ),
        ]
    )
    return items


def scaffold(
    dest: str | Path,
    force: bool = False,
    dry_run: bool = False,
    git_init: bool = False,
) -> list[Action]:
    """Create the standard project layout.

    Args:
        dest: Project folder to create.
        force: Overwrite starter files when the folder already has content.
        dry_run: Print what would happen and write nothing.
        git_init: Run ``git init`` in the new folder. Off by default so tests
            and classroom demos never create a repository by accident.

    Returns:
        List of planned or completed :class:`Action` rows.

    Raises:
        FileExistsError: If ``dest`` exists, is not empty and ``force`` is false.
    """
    destination = Path(dest)
    if destination.exists():
        has_content = any(destination.iterdir())
        if has_content and not force:
            raise FileExistsError(
                f"{destination} already exists and is not empty. Use --force to overwrite."
            )

    actions: list[Action] = []
    if not dry_run:
        destination.mkdir(parents=True, exist_ok=True)

    for path, kind, content in _targets(destination):
        actions.append(Action(path=path.relative_to(destination).as_posix(), kind=kind))
        if dry_run:
            continue
        if kind == "folder":
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content or "", encoding="utf-8")

    if git_init:
        actions.append(Action(path=".git/", kind="git"))
        if not dry_run:
            try:
                subprocess.run(["git", "init"], cwd=destination, check=True, capture_output=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise RuntimeError(f"git init failed in {destination}: {exc}") from exc

    return actions


def _render(actions: list[Action], dest: Path, dry_run: bool) -> str:
    """Render a short report for the terminal."""
    verb = "would create" if dry_run else "created"
    lines = [f"{'DRY RUN: ' if dry_run else ''}{verb} {len(actions)} items in {dest}"]
    lines.extend(f"  {action.kind:6} {action.path}" for action in actions)
    lines.append("")
    lines.append("Next: cd into the folder, run 'git init' when ready, then make two commits.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the scaffolder.

    Args:
        argv: Optional argument list, mainly for tests.

    Returns:
        ``0`` on success, ``1`` when the destination already exists.
    """
    parser = argparse.ArgumentParser(description="Create a standard AI project folder.")
    parser.add_argument("--dest", required=True, help="Project folder to create.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing project.")
    parser.add_argument("--dry-run", action="store_true", help="Show actions without writing.")
    parser.add_argument("--git-init", action="store_true", help="Also run git init.")
    parser.add_argument("--json", action="store_true", help="Print the action list as JSON.")
    args = parser.parse_args(argv)

    try:
        actions = scaffold(
            args.dest,
            force=args.force,
            dry_run=args.dry_run,
            git_init=args.git_init,
        )
    except (FileExistsError, RuntimeError) as exc:
        print(f"ERROR {exc}")
        return 1

    if args.json:
        print(json.dumps([action.__dict__ for action in actions], indent=2))
    else:
        print(_render(actions, Path(args.dest), args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
