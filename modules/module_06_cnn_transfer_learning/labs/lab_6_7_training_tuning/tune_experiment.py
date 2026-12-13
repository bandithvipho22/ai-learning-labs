"""Lab 6.7: random search with ReduceLROnPlateau, early stopping and checkpoints.

Run eight trials on the synthetic smoke config::

    python labs/lab_6_7_training_tuning/tune_experiment.py --smoke

The best trial is retrained with the scheduler and early stopping active. The
search writes ``outputs/lab_6_7/tuning/experiments.csv`` and the winner writes a
full run folder with ``best.pt`` and ``run_summary.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from cnnlab import tune  # noqa: E402
from cnnlab.config import load_config, smoke_override  # noqa: E402
from cnnlab.train import run_training  # noqa: E402
from labkit import set_seed  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Random hyperparameter search")
    parser.add_argument(
        "--config",
        default=str(MODULE_ROOT / "configs" / "small_cnn.yaml"),
        help="base YAML",
    )
    parser.add_argument("--trials", type=int, default=8, help="number of trials")
    parser.add_argument("--epochs", type=int, default=None, help="epochs per trial")
    parser.add_argument("--smoke", action="store_true", help="synthetic CPU search")
    parser.add_argument("--device", default=None, help="cpu, cuda or auto")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_7"),
        help="artefact folder",
    )
    args = parser.parse_args(argv)
    set_seed(42)
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)

    base = load_config(args.config)
    if args.smoke:
        base = smoke_override(base)
    base = dataclasses.replace(
        base,
        train=dataclasses.replace(
            base.train,
            scheduler="plateau",
            scheduler_patience=1,
            early_stopping_patience=2,
        ),
    )
    epochs = args.epochs or (1 if args.smoke else 3)
    print(f"Searching {args.trials} trials for {epochs} epoch(s) each")
    rows = tune.random_search(
        base,
        trials=args.trials,
        epochs=epochs,
        smoke=args.smoke,
        device=args.device or ("cpu" if args.smoke else None),
        output_dir=root / "tuning",
        seed=42,
    )
    valid = [row for row in rows if row["val_loss"] != ""]
    if not valid:
        print("Every trial failed; inspect tuning/experiments.csv")
        return 1
    best = min(valid, key=lambda row: float(row["val_loss"]))
    print(
        f"\nBest trial #{best['trial']}: lr={best['lr']:.2e} batch={best['batch_size']} "
        f"dropout={best['dropout']} wd={best['weight_decay']:.1e} "
        f"val_acc={float(best['val_accuracy']):.3f}"
    )

    chosen = tune.Trial(
        index=int(best["trial"]),
        lr=float(best["lr"]),
        batch_size=int(best["batch_size"]),
        dropout=float(best["dropout"]),
        weight_decay=float(best["weight_decay"]),
    )
    final_config = tune.trial_config(base, chosen)
    final_config = dataclasses.replace(
        final_config,
        run_name="best_trial",
        train=dataclasses.replace(
            final_config.train,
            output_dir=str(root),
            run_name="best_trial",
            epochs=max(3, final_config.train.epochs),
            early_stopping_patience=3,
        ),
    )
    print("\nRetraining the best trial with scheduler and early stopping")
    result = run_training(final_config, device=args.device or ("cpu" if args.smoke else None))
    history = tune.load_history(Path(result["run_dir"]))
    diagnosis = tune.diagnose_history(history)
    print(f"Diagnosis: {diagnosis.label.upper()} - {diagnosis.advice}")
    print(f"Experiments: {root / 'tuning' / 'experiments.csv'}")
    print(f"Best run  : {result['run_dir']}")
    print(f"Best weights: {Path(result['run_dir']) / 'best.pt'}")
    print(f"Curves    : {Path(result['run_dir']) / 'learning_curves.png'}")
    print(f"Summary   : {result['summary_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
