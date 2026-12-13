"""Lab 6.7: train the same configuration with three seeds and report mean +/- std.

Run::

    python labs/lab_6_7_training_tuning/seed_variance.py --smoke

A single lucky run is not evidence. The handbook asks for three seeds and a
spread. The script writes ``seed_variance.csv`` and a small bar chart with error
bars.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from labkit import save_json, set_seed
from labkit.plotting import save_figure, set_style

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from cnnlab import tune  # noqa: E402
from cnnlab.config import load_config, smoke_override  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed variance over three runs")
    parser.add_argument(
        "--config",
        default=str(MODULE_ROOT / "configs" / "small_cnn.yaml"),
        help="base YAML",
    )
    parser.add_argument("--smoke", action="store_true", help="synthetic CPU runs")
    parser.add_argument("--device", default=None, help="cpu, cuda or auto")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_7" / "seed_variance"),
        help="artefact folder",
    )
    args = parser.parse_args(argv)
    set_seed(42)
    base = load_config(args.config)
    if args.smoke:
        base = smoke_override(base)
    result = tune.seed_variance(
        base,
        seeds=(1, 2, 3),
        smoke=args.smoke,
        device=args.device or ("cpu" if args.smoke else None),
        output_dir=args.output_dir,
    )
    print("\n== Seed variance ==")
    for row in result["rows"]:
        print(
            f"  seed {row['seed']}: val accuracy {row['val_accuracy']:.3f} "
            f"test {row['test_accuracy']:.3f}"
        )
    print(
        f"\n  mean +/- std validation accuracy: "
        f"{result['mean_accuracy']:.3f} +/- {result['std_accuracy']:.3f}"
    )
    print("  Report the mean and spread, not just the best lucky run.")

    output_dir = Path(args.output_dir)
    set_style()
    fig, axis = plt.subplots(figsize=(6, 3.6))
    axis.bar(
        [str(seed) for seed in result["seeds"]],
        [row["val_accuracy"] for row in result["rows"]],
        yerr=result["std_accuracy"],
        capsize=6,
        color="#1f4e79",
    )
    axis.set_xlabel("seed")
    axis.set_ylabel("validation accuracy")
    axis.set_ylim(0, 1.05)
    axis.set_title("Same settings, three seeds")
    chart = save_figure(fig, output_dir / "seed_variance.png")
    json_path = save_json(output_dir / "seed_variance.json", result)
    print(f"  CSV   : {output_dir / 'seed_variance.csv'}")
    print(f"  chart : {chart}")
    print(f"  JSON  : {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
