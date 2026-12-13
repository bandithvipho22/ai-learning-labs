"""Run the seven-stage lifecycle twice: once to success, once to a loop-back.

Run from the module folder::

    python labs/lab_3_3_lifecycle/run_pipeline.py

The first run uses a 0.50 target and completes. The second uses learning rate 0
so the 0.95 target is missed; the pipeline stops after evaluation and names the
next action. Reading both ``lifecycle.md`` files side by side is the lesson.
"""

from __future__ import annotations

from pathlib import Path

from blueprint.pipeline import PipelineResult, load_config, run_pipeline

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_3_3"


def show(result: PipelineResult) -> None:
    """Print a compact stage table for one run."""
    print(f"\nRun folder: {result.run_dir}")
    for stage in result.stages:
        print(
            f"  {stage.name:<13} {stage.status:<8} {stage.seconds:6.2f}s  "
            f"in: {', '.join(stage.inputs)}  out: {', '.join(stage.outputs)}"
        )
    print(f"Metrics: {result.metrics}")
    if result.stopped:
        print(f"STOPPED: {result.recommendation['headline']}")
        print(f"ACTION : {result.recommendation['action']}")
    print(f"Manifest: {result.manifest_path}")
    print(f"Lifecycle: {result.lifecycle_path}")


def main() -> int:
    """Execute the success run and the loop-back run."""
    success_config = load_config(MODULE_ROOT / "configs" / "pipeline_smoke.yaml")
    print("=== Run 1: target is reachable ===")
    success = run_pipeline(success_config, output_root=OUTPUT)
    show(success)

    stop_config = load_config(MODULE_ROOT / "configs" / "pipeline_stop_demo.yaml")
    print("\n=== Run 2: target is missed on purpose ===")
    stopped = run_pipeline(stop_config, output_root=OUTPUT)
    show(stopped)

    print("\nOpen the two lifecycle.md files and compare the mermaid diagrams.")
    print("Run 1 flows left to right. Run 2 has a dashed arrow from evaluate to collect.")
    print("That dashed arrow is the handbook's loop: poor results send you back to the data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
