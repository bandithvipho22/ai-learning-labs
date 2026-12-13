#!/usr/bin/env python
"""Build one browsable HTML page for every lab output.

The labs write figures, CSV files, JSON summaries and Markdown reports under
``labs/module_*/outputs/`` (and a few projects use ``reports/``). This script
collects them into a single local page so a learner can see the whole run at a
glance instead of hunting through folders.

Run from anywhere:

    python labs/scripts/preview_outputs.py
    python labs/scripts/preview_outputs.py --open

The page is written to ``labs/outputs.html`` and is ignored by git.
"""

from __future__ import annotations

import argparse
import html
import webbrowser
from pathlib import Path

LABS_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".webp"}
TEXT_SUFFIXES = {".csv", ".json", ".md", ".txt", ".html"}
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".gitkeep"}


def collect(labs_root: Path) -> dict[str, list[Path]]:
    """Group output files by module folder, including nested projects."""
    grouped: dict[str, list[Path]] = {}
    for module in sorted(labs_root.glob("module_*")):
        files: list[Path] = []
        folders = [module / "outputs", module / "reports"]
        folders.extend(module.rglob("outputs"))
        folders.extend(module.rglob("reports"))
        seen: set[Path] = set()
        for folder in folders:
            if folder in seen or not folder.is_dir():
                continue
            seen.add(folder)
            for path in folder.rglob("*"):
                if not path.is_file():
                    continue
                if any(part in SKIP_PARTS for part in path.parts):
                    continue
                if path.suffix.lower() in IMAGE_SUFFIXES | TEXT_SUFFIXES:
                    files.append(path)
        if files:
            grouped[module.name] = sorted(set(files))
    return grouped


def _card(path: Path, root: Path) -> str:
    relative = path.relative_to(root).as_posix()
    label = html.escape(path.name)
    size_kb = max(1, round(path.stat().st_size / 1024))
    if path.suffix.lower() in IMAGE_SUFFIXES:
        preview = (
            f'<a href="{relative}" target="_blank">'
            f'<img src="{relative}" alt="{label}" loading="lazy"></a>'
        )
    else:
        preview = f'<div class="file">.{html.escape(path.suffix.lstrip("."))}</div>'
    return (
        f'<figure class="card">{preview}'
        f'<figcaption><a href="{relative}" target="_blank">{label}</a>'
        f"<span>{size_kb} KB</span></figcaption></figure>"
    )


def build_page(grouped: dict[str, list[Path]], root: Path) -> str:
    """Return the complete HTML document."""
    total = sum(len(files) for files in grouped.values())
    sections = []
    for module, files in grouped.items():
        cards = "\n".join(_card(path, root) for path in files)
        sections.append(
            f"<section><h2>{html.escape(module)} <span>{len(files)} files</span></h2>"
            f'<div class="grid">{cards}</div></section>'
        )
    body = "\n".join(sections) or "<p>No outputs yet. Run a lab smoke target first.</p>"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Models with Python - lab outputs</title>
<style>
  :root {{ color-scheme: light dark; --ink: #1f2937; --muted: #6b7280; --line: #e5e7eb; }}
  body {{ font: 15px/1.55 system-ui, sans-serif; margin: 2rem auto; max-width: 1200px; padding: 0 1rem; color: var(--ink); }}
  h1 {{ margin-bottom: .2rem; }}
  p.lede {{ color: var(--muted); margin-top: 0; }}
  h2 {{ border-bottom: 2px solid var(--line); padding-bottom: .4rem; margin-top: 2.5rem; }}
  h2 span {{ color: var(--muted); font-size: .85rem; font-weight: 400; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 1rem; }}
  .card {{ margin: 0; border: 1px solid var(--line); border-radius: 10px; overflow: hidden; background: Canvas; }}
  .card img {{ width: 100%; height: 170px; object-fit: contain; background: #f8fafc; display: block; }}
  .file {{ height: 170px; display: grid; place-items: center; font-size: 2rem; color: var(--muted); background: #f8fafc; }}
  figcaption {{ padding: .55rem .7rem; display: flex; justify-content: space-between; gap: .5rem; font-size: .8rem; }}
  figcaption a {{ color: inherit; text-decoration: none; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  figcaption span {{ color: var(--muted); white-space: nowrap; }}
  @media (prefers-color-scheme: dark) {{ .card img, .file {{ background: #111827; }} }}
</style>
</head>
<body>
<h1>Lab outputs</h1>
<p class="lede">{total} generated files. Regenerate with a module smoke/run target, then refresh this page.</p>
{body}
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=LABS_ROOT,
        help="Folder containing the module_* workspaces (default: labs/).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=LABS_ROOT / "outputs.html",
        help="HTML file to write (default: labs/outputs.html).",
    )
    parser.add_argument("--open", action="store_true", help="Open the page in a browser.")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    grouped = collect(root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build_page(grouped, root), encoding="utf-8")
    print(f"Wrote {args.out} ({sum(len(v) for v in grouped.values())} files)")
    if args.open:
        webbrowser.open(args.out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
