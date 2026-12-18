"""Reusable Lab 2.3 workflow: compare MLP, CNN, GRU and TinyViT on one split.

Both ``dlfund.cli`` and ``architecture_tour.ipynb`` call into this module so
configurations, batch-size probing, mixed-precision training and output reports
never drift apart.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from labkit import (
    ExperimentRun,
    get_device,
    load_yaml,
    reset_peak_memory,
    set_seed,
    write_run_summary,
)

from dlfund.count import count_parameters
from dlfund.data import (
    CONFIGS_DIR,
    MODULE_ROOT,
    ArrayData,
    batch_arrays,
    make_arrays,
    make_loaders,
    make_tensor_datasets,
    resolve_data_root,
)
from dlfund.models import MODEL_NAMES, build_model
from dlfund.train import TrainResult, probe_batch_size, train_model
from dlfund.viz import plot_architecture_tradeoffs, plot_comparison

LOGGER = logging.getLogger("dlfund")
DEFAULT_CONFIG = CONFIGS_DIR / "compare.yaml"
SMOKE_CONFIG = CONFIGS_DIR / "smoke.yaml"
PARAMETER_BUDGET = 2_000_000

COMPARISON_COLUMNS: tuple[str, ...] = (
    "architecture",
    "parameters",
    "seconds",
    "peak_gpu_memory_gb",
    "val_accuracy",
    "val_loss",
    "device",
)


@dataclass(frozen=True)
class ArchitectureCompareConfig:
    """Configuration shared between the Lab 2.3 notebook and CLI."""

    smoke: bool = False
    per_class: int = 1000
    epochs: int = 3
    batch_size: int = 32
    learning_rate: float = 1e-3
    image_size: int = 32
    models: tuple[str, ...] = MODEL_NAMES
    seed: int = 42
    device: str | None = None
    precision: str = "auto"
    download: bool = True
    data_root: str | None = None
    lab_output_subdir: str = "outputs/lab_2_3"
    save_checkpoint: bool | None = None

    def validated(self) -> ArchitectureCompareConfig:
        """Validate budgets and clamp smoke settings."""
        if self.batch_size > 128:
            raise ValueError("batch_size must stay at or below 128 for the 8 GB budget")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        for name in self.models:
            if name not in MODEL_NAMES:
                raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
        per_class = min(self.per_class, 30) if self.smoke else self.per_class
        epochs = min(self.epochs, 1) if self.smoke else self.epochs
        batch_size = min(self.batch_size, 16) if self.smoke else self.batch_size
        download = False if self.smoke else self.download
        save_ckpt = (not self.smoke) if self.save_checkpoint is None else self.save_checkpoint
        return replace(
            self,
            per_class=per_class,
            epochs=epochs,
            batch_size=batch_size,
            download=download,
            models=tuple(self.models),
            save_checkpoint=save_ckpt,
        )


@dataclass
class ArchitectureCompareResult:
    """Artifacts and per-model results of one Lab 2.3 comparison run."""

    config: ArchitectureCompareConfig
    data: ArrayData
    rows: list[dict[str, Any]]
    histories: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    train_results: dict[str, TrainResult] = field(default_factory=dict)
    run_dir: Path = Path()
    csv_path: Path = Path()
    json_path: Path = Path()
    accuracy_chart: Path = Path()
    tradeoffs_chart: Path = Path()
    guide_path: Path = Path()
    best_checkpoint_path: Path | None = None


def _config_value(config: dict[str, Any], *keys: str, default: Any) -> Any:
    value: Any = config
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def load_compare_config(
    path: str | Path | None = None,
    *,
    smoke: bool = False,
    epochs: int | None = None,
    per_class: int | None = None,
    batch_size: int | None = None,
    models: list[str] | tuple[str, ...] | None = None,
    device: str | None = None,
    precision: str = "auto",
    data_root: str | None = None,
    no_download: bool = False,
) -> ArchitectureCompareConfig:
    """Build an :class:`ArchitectureCompareConfig` from YAML plus overrides."""
    chosen = Path(path) if path else (SMOKE_CONFIG if smoke else DEFAULT_CONFIG)
    raw: dict[str, Any] = {}
    if chosen.exists():
        raw = load_yaml(chosen)
    else:
        LOGGER.warning("Config %s not found; using built-in defaults.", chosen)

    resolved_per_class = (
        per_class
        if per_class is not None
        else int(_config_value(raw, "data", "per_class", default=30 if smoke else 1000))
    )
    resolved_epochs = (
        epochs
        if epochs is not None
        else int(_config_value(raw, "train", "epochs", default=1 if smoke else 3))
    )
    resolved_batch = (
        batch_size
        if batch_size is not None
        else int(_config_value(raw, "data", "batch_size", default=16 if smoke else 32))
    )
    resolved_models = tuple(models or _config_value(raw, "models", default=list(MODEL_NAMES)))
    download = bool(_config_value(raw, "data", "download", default=True)) and not (
        smoke or no_download
    )
    subdir = str(
        _config_value(raw, "output_dir", default="outputs/smoke" if smoke else "outputs/lab_2_3")
    )
    cfg = ArchitectureCompareConfig(
        smoke=smoke,
        per_class=resolved_per_class,
        epochs=resolved_epochs,
        batch_size=resolved_batch,
        learning_rate=float(_config_value(raw, "train", "learning_rate", default=1e-3)),
        image_size=int(_config_value(raw, "data", "image_size", default=32)),
        models=resolved_models,
        device=device,
        precision=precision,
        download=download,
        data_root=data_root or str(_config_value(raw, "data", "root", default="data")),
        lab_output_subdir=subdir,
    )
    return cfg.validated()


def format_comparison_table(rows: list[dict[str, Any]]) -> str:
    """Format comparison rows as a fixed-width plain-text table."""
    headers = ("Model", "Params", "Seconds", "Peak GPU GB", "Val accuracy")
    body = [
        (
            str(row["architecture"]).upper(),
            f"{int(row['parameters']):,}",
            f"{float(row['seconds']):.2f}",
            "n/a" if row["peak_gpu_memory_gb"] is None else f"{row['peak_gpu_memory_gb']:.3f}",
            f"{float(row['val_accuracy']):.1%}",
        )
        for row in rows
    ]
    widths = [len(head) for head in headers]
    for line in body:
        widths = [max(width, len(value)) for width, value in zip(widths, line, strict=True)]

    def render(values: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(width) for value, width in zip(values, widths, strict=True))

    lines = [render(headers), "  ".join("-" * width for width in widths)]
    lines.extend(render(line) for line in body)
    return "\n".join(lines)


def write_comparison_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write comparison rows as CSV with :data:`COMPARISON_COLUMNS`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COMPARISON_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: ("" if row[key] is None else row[key]) for key in COMPARISON_COLUMNS}
            )
    return path


def write_when_to_use(path: Path, rows: list[dict[str, Any]], source: str, epochs: int) -> Path:
    """Write the generated architecture guide with measured numbers."""
    lines = [
        "# When to use which architecture",
        "",
        f"Same five-class {source} split, {epochs} epoch(s) per model. "
        "All four models are deliberately tiny: each has fewer than 2,000,000 parameters.",
        "",
        "| Architecture | Parameters | Seconds | Peak GPU memory | Validation accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        memory = (
            "n/a (CPU)"
            if row["peak_gpu_memory_gb"] is None
            else f"{row['peak_gpu_memory_gb']:.3f} GB"
        )
        lines.append(
            f"| {str(row['architecture']).upper()} | {int(row['parameters']):,} | "
            f"{float(row['seconds']):.2f} | {memory} | {float(row['val_accuracy']):.1%} |"
        )
    best = max(rows, key=lambda row: float(row["val_accuracy"]))
    lines.extend(
        [
            "",
            "## Choosing in practice",
            "",
            f"- **On this run, {str(best['architecture']).upper()} had the best validation accuracy.** "
            "A tiny synthetic split is a smoke test, not a benchmark; confirm on real data.",
            "- **CNN** is the default for images. Small filters are reused everywhere, so it learns "
            "edges and textures with far fewer weights than an MLP. Start here for image tasks.",
            "- **MLP** is the simplest baseline and fine for tabular data or a classifier head. "
            "Flattening an image throws away which pixel is next to which.",
            "- **GRU** (or an LSTM) suits ordered data such as time series and text. Treating image "
            "rows as a sequence technically works but ignores the 2-D neighbourhood.",
            "- **Vision Transformer** looks at every patch with attention. It shines with large "
            "datasets and long training; a tiny ViT often loses to a CNN on small data.",
            "- Add complexity only when a simpler baseline's error justifies it. Measure seconds, "
            "memory and accuracy together, not accuracy alone.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "uv run python -m dlfund.cli compare --epochs 3",
            "uv run python -m dlfund.cli compare --epochs 3 --simulate-8gb",
            "uv run python -m dlfund.cli smoke",
            "```",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_architecture_comparison(
    config: ArchitectureCompareConfig | None = None,
    *,
    out_dir: str | Path | None = None,
    tag: str | None = None,
    console: bool = True,
) -> ArchitectureCompareResult:
    """Train every selected architecture on the exact same split and write artifacts."""
    cfg = (config or ArchitectureCompareConfig()).validated()
    device = get_device(cfg.device) if cfg.device else get_device()

    explicit_out = out_dir is not None
    lab_parent = MODULE_ROOT / cfg.lab_output_subdir
    auto_tag = tag or ("smoke" if cfg.smoke else None)
    run_cm = (
        ExperimentRun.at(out_dir, config=cfg, console=console)
        if explicit_out
        else ExperimentRun.create(lab_parent, config=cfg, tag=auto_tag, console=console)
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
            "Data: %s, %d train / %d val, classes=%s | device=%s",
            data.source,
            len(data.x_train),
            len(data.x_val),
            data.class_names,
            device,
        )

        rows: list[dict[str, Any]] = []
        histories: dict[str, list[dict[str, float]]] = {}
        train_results: dict[str, TrainResult] = {}
        tensor_datasets = make_tensor_datasets(data)
        best_model: torch.nn.Module | None = None
        best_arch = ""
        best_acc = -1.0

        for name in cfg.models:
            run.log("\nTraining %s ...", name.upper())
            set_seed(cfg.seed)
            model = build_model(name, num_classes=data.num_classes, image_size=data.image_size)
            parameters = count_parameters(model)
            if parameters > PARAMETER_BUDGET:
                raise ValueError(
                    f"{name} has {parameters:,} parameters; the lab limit is {PARAMETER_BUDGET:,}"
                )

            images, labels = batch_arrays(data, batch_size=cfg.batch_size)
            batch_size = probe_batch_size(
                model,
                images,
                labels,
                device=device,
                start=cfg.batch_size,
                min_batch=min(4, cfg.batch_size),
            )
            train_loader, val_loader = make_loaders(
                data,
                batch_size=batch_size,
                num_workers=0,
                seed=cfg.seed,
                datasets=tensor_datasets,
            )
            reset_peak_memory()
            result = train_model(
                model,
                train_loader,
                val_loader,
                epochs=cfg.epochs,
                learning_rate=cfg.learning_rate,
                device=device,
                precision=cfg.precision,
                seed=cfg.seed,
            )
            memory = result.peak_memory_gb if result.device.startswith("cuda") else None
            row = {
                "architecture": name,
                "parameters": parameters,
                "seconds": result.seconds,
                "peak_gpu_memory_gb": memory,
                "val_accuracy": result.val_accuracy,
                "val_loss": result.val_loss,
                "device": result.device,
            }
            rows.append(row)
            histories[name] = result.history
            train_results[name] = result

            if result.val_accuracy > best_acc:
                best_acc = result.val_accuracy
                best_model = model.cpu()
                best_arch = name
            else:
                del model
            if result.device.startswith("cuda"):
                torch.cuda.empty_cache()

            write_run_summary(
                run.path / name,
                device=result.device,
                gpu_name=(
                    torch.cuda.get_device_name(0) if result.device.startswith("cuda") else None
                ),
                peak_memory_gb=memory,
                batch_size=batch_size,
                image_size=data.image_size,
                epochs=cfg.epochs,
                seconds=result.seconds,
                metrics={
                    "val_accuracy": result.val_accuracy,
                    "val_loss": result.val_loss,
                    "history": result.history,
                },
                extra={
                    "architecture": name,
                    "parameters": parameters,
                    "precision": result.precision,
                    "images_per_sec": result.images_per_sec,
                    "data_source": data.source,
                    "classes": data.class_names,
                },
            )
            run.log(
                "  %s params (%s), %.2fs (%.0f img/s), val accuracy %.1f%%, peak %s",
                f"{parameters:,}",
                result.precision,
                result.seconds,
                result.images_per_sec,
                result.val_accuracy * 100.0,
                f"{memory:.3f} GB" if memory is not None else "n/a",
            )

        best_ckpt: Path | None = None
        if cfg.save_checkpoint and best_model is not None:
            best_ckpt = run.save_checkpoint(
                best_model,
                name="model.pth",
                architecture=best_arch,
                val_accuracy=best_acc,
            )

        csv_path = write_comparison_csv(rows, run.file_path("comparison.csv"))
        json_path = run.file_path("comparison.json")
        json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

        accuracy_chart = plot_comparison(
            [str(row["architecture"]).upper() for row in rows],
            [float(row["val_accuracy"]) for row in rows],
            run.figure_path("accuracy.png"),
            title=f"Four tiny architectures, same five-class split ({data.source})",
        )
        tradeoffs_chart = plot_architecture_tradeoffs(
            rows,
            run.figure_path("tradeoffs.png"),
            title=f"Architecture trade-offs ({data.source}, {cfg.epochs} epoch(s))",
        )
        if explicit_out:
            shutil.copy2(accuracy_chart, run.file_path("accuracy.png"))

        guide_path = write_when_to_use(
            run.file_path("when-to-use-what.md"), rows, data.source, cfg.epochs
        )

        winner = max(rows, key=lambda item: float(item["val_accuracy"]))
        run.save_metrics(
            {
                "data_source": data.source,
                "best_architecture": winner["architecture"],
                "best_val_accuracy": winner["val_accuracy"],
                "per_model": {
                    str(r["architecture"]): {
                        "val_accuracy": r["val_accuracy"],
                        "val_loss": r["val_loss"],
                        "seconds": r["seconds"],
                        "images_per_sec": train_results[str(r["architecture"])].images_per_sec,
                        "parameters": r["parameters"],
                        "peak_gpu_memory_gb": r["peak_gpu_memory_gb"],
                        "precision": train_results[str(r["architecture"])].precision,
                    }
                    for r in rows
                },
            }
        )

    return ArchitectureCompareResult(
        config=cfg,
        data=data,
        rows=rows,
        histories=histories,
        train_results=train_results,
        run_dir=run.path,
        csv_path=csv_path,
        json_path=json_path,
        accuracy_chart=run.path / "accuracy.png" if explicit_out else accuracy_chart,
        tradeoffs_chart=tradeoffs_chart,
        guide_path=guide_path,
        best_checkpoint_path=best_ckpt,
    )
