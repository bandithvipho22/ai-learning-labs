"""Lab 4.3: measure how much a random split inflates accuracy (thin CLI over ``imgprep.leak_demo``)."""

from __future__ import annotations

import json
from pathlib import Path

from imgprep.leak_demo import evaluate_models, make_scenes, plot_leak_comparison

__all__ = ["evaluate_models", "make_scenes", "plot_leak_comparison"]

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_3"


def main() -> int:
    """Run the leak demonstration and save a chart."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    features, labels, groups = make_scenes()
    print(f"Images: {len(labels)} from {len(set(groups.tolist()))} scenes")
    print("Each scene has 10 near-duplicate photos; the label belongs to the scene.")
    result = evaluate_models(features, labels, groups)
    print(f"\nRandom split  test scenes {result['random_test_scenes']}")
    print(f"  accuracy: {result['random_accuracy']:.3f}")
    print(f"Group split   test scenes {result['group_test_scenes']}")
    print(f"  accuracy: {result['group_accuracy']:.3f}")
    print(f"\nInflation from leakage: {result['random_accuracy'] - result['group_accuracy']:+.3f}")

    path = plot_leak_comparison(result, OUTPUT / "deliberate_leak.png")
    print(f"Chart: {path}")
    (OUTPUT / "deliberate_leak.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
