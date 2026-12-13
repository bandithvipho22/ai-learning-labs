"""Validate the three canvases and render each one to markdown and PNG.

Run from the module folder::

    python labs/lab_3_1_problem_definition/render_canvas.py

Expected result: the invoice and container canvases pass. The empty template
fails on purpose: the error list is your to-do list.
"""

from __future__ import annotations

from pathlib import Path

from blueprint.canvas import (
    describe_canvas,
    load_canvas,
    render_markdown,
    render_png,
    smart_checklist,
    validate_canvas,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_3_1"
CANVASES = {
    "canvas_invoice": MODULE_ROOT / "configs" / "canvas_invoice.yaml",
    "canvas_container": MODULE_ROOT / "configs" / "canvas_container.yaml",
    "canvas_template": MODULE_ROOT / "configs" / "canvas_template.yaml",
}


def main() -> int:
    """Render every canvas and print a short review."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, path in CANVASES.items():
        canvas = load_canvas(path)
        check = validate_canvas(canvas)
        markdown_path = OUTPUT / f"{name}.md"
        png_path = OUTPUT / f"{name}.png"
        markdown_path.write_text(render_markdown(canvas, check), encoding="utf-8")
        render_png(canvas, png_path, check)

        print(f"\n{name}: {describe_canvas(canvas)}")
        print(f"  validation: {check.summary()}")
        for message in check.errors:
            print(f"  ERROR {message}")
        for message in check.warnings:
            print(f"  WARN  {message}")
        print(
            "  SMART     : "
            + " ".join(
                f"{item['letter']}={'yes' if item['ok'] else 'no'}"
                for item in smart_checklist(canvas)
            )
        )
        print(f"  markdown  : {markdown_path}")
        print(f"  image     : {png_path}")

    print(
        "\nThe template is meant to fail. Fill it in, then run "
        "`python -m blueprint.cli canvas --canvas configs/canvas_template.yaml`."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
