"""Reusable Lab 2.1 workflow: one five-class image task solved three ways.

Both the Lab 2.1 CLI script and the interactive Jupyter notebook import and run
these functions so there is zero duplicated model, feature or reporting logic.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from labkit import ExperimentRun, load_yaml, set_seed

from dlfund.baselines import (
    classical_predictions,
    colour_histograms,
    hog_like,
    nearest_centroid_predict,
    per_class_accuracy,
)
from dlfund.count import count_parameters
from dlfund.data import (
    CONFIGS_DIR,
    OUTPUTS_DIR,
    ArrayData,
    make_arrays,
    make_loaders,
    resolve_data_root,
)
from dlfund.models import build_model
from dlfund.train import TrainResult, predict_labels, train_model
from dlfund.viz import (
    plot_ai_ml_dl,
    plot_comparison,
    plot_per_class_accuracy,
    plot_sample_grid,
    plot_training_curves,
)


@dataclass(frozen=True)
class ThreeWaysConfig:
    """Configuration shared between the Lab 2.1 notebook and CLI."""

    smoke: bool = False
    per_class: int | None = None
    epochs: int | None = None
    batch_size: int | None = None
    learning_rate: float = 1e-2
    image_size: int = 32
    seed: int = 42
    device: str | None = None
    precision: str = "auto"
    download: bool = True
    data_root: str | None = None
    save_checkpoint: bool | None = None

    def resolved(self) -> ThreeWaysConfig:
        """Fill mode-dependent defaults into a concrete configuration."""
        epochs = self.epochs if self.epochs is not None else (1 if self.smoke else 5)
        per_class = self.per_class if self.per_class is not None else (30 if self.smoke else 500)
        batch_size = self.batch_size if self.batch_size is not None else (8 if self.smoke else 32)
        download = False if self.smoke else self.download
        save_ckpt = (not self.smoke) if self.save_checkpoint is None else self.save_checkpoint
        return replace(
            self,
            epochs=epochs,
            per_class=per_class,
            batch_size=batch_size,
            download=download,
            save_checkpoint=save_ckpt,
        )


@dataclass
class ThreeWaysResult:
    """All artifacts and metrics produced by one Lab 2.1 experiment."""

    config: ThreeWaysConfig
    data: ArrayData
    rule_accuracy: float
    classical: dict[str, float]
    mlp_result: TrainResult
    mlp_parameters: int
    run_dir: Path
    comparison_chart: Path
    diagram_chart: Path
    curves_chart: Path
    samples_chart: Path
    per_class_chart: Path
    findings_path: Path
    checkpoint_path: Path | None


def load_three_ways_config(path: str | Path | None = None, **overrides: Any) -> ThreeWaysConfig:
    """Load Lab 2.1 settings from YAML (default ``configs/three_ways.yaml``) plus overrides."""
    chosen = Path(path) if path else (CONFIGS_DIR / "three_ways.yaml")
    raw = load_yaml(chosen) if chosen.is_file() else {}
    data_cfg = raw.get("data", {})
    train_cfg = raw.get("train", {})
    base = ThreeWaysConfig(
        per_class=data_cfg.get("per_class"),
        epochs=train_cfg.get("epochs"),
        batch_size=data_cfg.get("batch_size"),
        learning_rate=float(train_cfg.get("learning_rate", 1e-2)),
        image_size=int(data_cfg.get("image_size", 32)),
        seed=int(raw.get("seed", 42)),
        precision=str(train_cfg.get("precision", "auto")),
        download=bool(data_cfg.get("download", True)),
        data_root=str(data_cfg["root"]) if "root" in data_cfg else None,
    )
    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    return replace(base, **clean_overrides)


def write_findings(
    path: Path,
    data_source: str,
    results: dict[str, float],
    classical: dict[str, float],
    mlp_accuracy: float,
    mlp_parameters: int,
    epochs: int,
) -> Path:
    """Write the generated findings markdown report."""
    ordered = dict(results)
    ordered["Small PyTorch MLP"] = mlp_accuracy
    winner = max(ordered, key=lambda key: ordered[key])
    lines = [
        "# Findings: three ways to solve the same five-class task",
        "",
        f"Data source: **{data_source}**. MLP trained for **{epochs} epoch(s)**.",
        "",
        "| Approach | Validation accuracy |",
        "|---|---:|",
    ]
    lines.extend(f"| {name} | {value:.1%} |" for name, value in ordered.items())
    lines.extend(
        [
            "",
            f"Classical details: logistic regression {classical['logistic_regression']:.1%}, "
            f"linear SVM {classical['svm']:.1%}.",
            f"The MLP has {mlp_parameters:,} parameters and learns its own features from pixels.",
            "",
            "## What the numbers say",
            "",
            f"- **Best approach here: {winner}.** Accuracy on this small validation split "
            "is noisy; treat differences of a few points as a tie.",
            "- The hand rule is a strong reminder that a simple baseline can work when "
            "colour alone separates the classes. It cannot see shape, texture or background.",
            "- Classical ML with gradient features usually beats the colour rule when shape "
            "matters, and it trains in seconds without a GPU.",
            "- The MLP sees raw pixels but ignores which pixels are neighbours. A CNN adds "
            "that structure back (Lab 2.3).",
            "",
            "## Reproduce",
            "",
            "```bash",
            "uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --smoke",
            "uv run python labs/lab_2_1_ai_ml_dl/three_ways.py --epochs 5 --device cuda",
            "```",
            "",
            "The full run may download CIFAR-10 into `data/` on first use. Tests never do.",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_three_ways(
    config: ThreeWaysConfig | None = None,
    *,
    out_dir: str | Path | None = None,
    tag: str | None = None,
    console: bool = True,
) -> ThreeWaysResult:
    """Execute the full three-way comparison and persist a standardised run folder.

    Args:
        config: Experiment settings; defaults to :class:`ThreeWaysConfig`.
        out_dir: Optional explicit folder (used when ``--out`` is given on the CLI).
            When omitted, a unique timestamped folder is created under
            ``outputs/lab_2_1/``.
        tag: Optional suffix on the timestamped folder (e.g. ``"smoke"``).
        console: Stream log lines to stdout.

    Returns:
        A :class:`ThreeWaysResult`.
    """
    cfg = (config or ThreeWaysConfig()).resolved()
    assert cfg.epochs is not None and cfg.per_class is not None and cfg.batch_size is not None

    explicit_out = out_dir is not None
    auto_tag = tag or ("smoke" if cfg.smoke else None)
    run_cm = (
        ExperimentRun.at(out_dir, config=cfg, console=console)
        if explicit_out
        else ExperimentRun.create(
            OUTPUTS_DIR / "lab_2_1", config=cfg, tag=auto_tag, console=console
        )
    )

    with run_cm as run:
        data = make_arrays(
            data_root=resolve_data_root(cfg.data_root),
            smoke=cfg.smoke,
            image_size=cfg.image_size,
            per_class=cfg.per_class,
            seed=cfg.seed,
            download=cfg.download,
        )
        run.log(
            "Loaded %s: %d train, %d val | classes=%s",
            data.source,
            len(data.x_train),
            len(data.x_val),
            data.class_names,
        )

        hist_train = colour_histograms(data.x_train)
        hist_val = colour_histograms(data.x_val)
        rule_preds = nearest_centroid_predict(hist_train, data.y_train, hist_val)
        rule_accuracy = float((rule_preds == data.y_val).mean())
        run.log("Approach 1 (hand colour rule): val_acc=%.1f%%", rule_accuracy * 100.0)

        features_train = hog_like(data.x_train)
        features_val = hog_like(data.x_val)
        cls_preds = classical_predictions(features_train, data.y_train, features_val, seed=cfg.seed)
        classical = {
            name: round(float((preds == data.y_val).mean()), 4) for name, preds in cls_preds.items()
        }
        best_classical_name = max(classical, key=lambda key: classical[key])
        run.log(
            "Approach 2 (classical ML): logreg=%.1f%%, linear_svm=%.1f%%",
            classical["logistic_regression"] * 100.0,
            classical["svm"] * 100.0,
        )

        set_seed(cfg.seed)
        train_loader, val_loader = make_loaders(data, batch_size=cfg.batch_size, seed=cfg.seed)
        model = build_model("mlp", num_classes=data.num_classes, image_size=data.image_size)
        mlp_params = count_parameters(model)
        ckpt_path = run.file_path("model.pth") if cfg.save_checkpoint else None

        def _log_epoch(row: dict[str, float]) -> None:
            run.log(
                "  MLP epoch %d/%d: train_loss=%.4f val_loss=%.4f val_acc=%.1f%%",
                int(row["epoch"]),
                cfg.epochs,
                row["train_loss"],
                row["val_loss"],
                row["val_accuracy"] * 100.0,
            )

        mlp_result = train_model(
            model,
            train_loader,
            val_loader,
            epochs=cfg.epochs,
            learning_rate=cfg.learning_rate,
            seed=cfg.seed,
            device=cfg.device,
            precision=cfg.precision,
            on_epoch=_log_epoch,
            checkpoint_path=ckpt_path,
        )

        best_classical = max(classical.values())
        chart_labels = ["Hand colour rule", "Best classical ML", "Small PyTorch MLP"]
        chart_values = [rule_accuracy, best_classical, mlp_result.val_accuracy]

        val_truth, mlp_preds = predict_labels(model, val_loader, device=mlp_result.device)
        per_class_scores = {
            "Colour rule": per_class_accuracy(data.y_val, rule_preds, data.num_classes),
            f"HOG ({best_classical_name})": per_class_accuracy(
                data.y_val, cls_preds[best_classical_name], data.num_classes
            ),
            "PyTorch MLP": per_class_accuracy(val_truth, mlp_preds, data.num_classes),
        }
        per_class_chart = plot_per_class_accuracy(
            per_class_scores,
            data.class_names,
            run.figure_path("per_class.png"),
            title=f"Per-class validation accuracy ({data.source})",
        )

        samples_chart = plot_sample_grid(
            data.x_train,
            data.y_train,
            data.class_names,
            run.figure_path("sample_images.png"),
            title=f"Sample training images ({data.source})",
        )
        curves_chart = plot_training_curves(
            mlp_result.history,
            run.figure_path("training_loss.png"),
            title="MLP training loss and validation accuracy",
        )
        comparison_chart = plot_comparison(
            chart_labels,
            chart_values,
            run.figure_path("comparison.png"),
            title=f"Three approaches, five classes ({data.source})",
        )
        diagram_chart = plot_ai_ml_dl(run.figure_path("ai_ml_dl.png"))

        if explicit_out:
            shutil.copy2(comparison_chart, run.file_path("comparison.png"))
            shutil.copy2(diagram_chart, run.file_path("ai_ml_dl.png"))

        findings_path = write_findings(
            run.file_path("findings.md"),
            data.source,
            {"Hand colour rule": rule_accuracy, "Best classical ML": best_classical},
            classical,
            mlp_result.val_accuracy,
            mlp_params,
            cfg.epochs,
        )

        metrics: dict[str, Any] = {
            "data_source": data.source,
            "rule_accuracy": round(rule_accuracy, 4),
            "classical": classical,
            "best_classical_accuracy": round(best_classical, 4),
            "mlp_val_accuracy": mlp_result.val_accuracy,
            "mlp_best_val_accuracy": mlp_result.best_val_accuracy,
            "mlp_val_loss": mlp_result.val_loss,
            "mlp_train_loss": mlp_result.train_loss,
            "mlp_parameters": mlp_params,
            "mlp_seconds": mlp_result.seconds,
            "device": mlp_result.device,
            "precision": mlp_result.precision,
            "peak_memory_gb": mlp_result.peak_memory_gb,
            "per_class_accuracy": per_class_scores,
            "history": mlp_result.history,
        }
        run.save_metrics(metrics)

    return ThreeWaysResult(
        config=cfg,
        data=data,
        rule_accuracy=rule_accuracy,
        classical=classical,
        mlp_result=mlp_result,
        mlp_parameters=mlp_params,
        run_dir=run.path,
        comparison_chart=comparison_chart,
        diagram_chart=diagram_chart,
        curves_chart=curves_chart,
        samples_chart=samples_chart,
        per_class_chart=per_class_chart,
        findings_path=findings_path,
        checkpoint_path=ckpt_path if ckpt_path and ckpt_path.is_file() else None,
    )
