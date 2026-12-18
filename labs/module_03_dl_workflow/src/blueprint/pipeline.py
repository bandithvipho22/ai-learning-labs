"""Run the seven-stage deep learning lifecycle on a tiny synthetic task.

The goal is not a great model. The goal is to see the *pipeline of artefacts*:
every stage declares what it consumes and what it leaves behind, the run folder
gets a hash manifest, and ``lifecycle.md`` shows where the loop back happens.

Stages::

    define -> collect -> prepare -> build -> evaluate -> deploy-stub -> monitor-stub

If validation accuracy is below the canvas target the pipeline stops after
``evaluate`` and prints a recommendation from a small lookup table.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from labkit import get_device, make_synthetic_imagefolder, set_seed, write_run_summary
from labkit.io import save_json

from blueprint.canvas import load_canvas, render_markdown, validate_canvas
from blueprint.manifest import build_manifest, write_manifest
from blueprint.splits import check_leakage, plan_split, split_summary

logger = logging.getLogger(__name__)

STAGE_NAMES = (
    "define",
    "collect",
    "prepare",
    "build",
    "evaluate",
    "deploy-stub",
    "monitor-stub",
)

STAGE_INPUTS: dict[str, tuple[str, ...]] = {
    "define": ("canvas YAML",),
    "collect": ("canvas", "data source"),
    "prepare": ("raw images", "labels.csv", "split strategy"),
    "build": ("train split", "config"),
    "evaluate": ("model.pt", "validation split"),
    "deploy-stub": ("model.pt", "evaluation metrics"),
    "monitor-stub": ("deployment contract", "metrics"),
}

STAGE_OUTPUTS: dict[str, tuple[str, ...]] = {
    "define": ("problem_canvas.md",),
    "collect": ("raw/", "labels.csv"),
    "prepare": ("dataset/", "splits.csv", "dataset_summary.json"),
    "build": ("model.pt", "training_log.json"),
    "evaluate": ("metrics.json", "run_summary.json"),
    "deploy-stub": ("deploy_stub.md", "deploy_stub.json"),
    "monitor-stub": ("monitor_stub.md", "monitoring_plan.json"),
}

DEFAULT_CONFIG: dict[str, Any] = {
    "canvas": "configs/canvas_smoke.yaml",
    "classes": ["cat", "dog"],
    "per_class": 20,
    "image_size": 32,
    "epochs": 2,
    "batch_size": 16,
    "learning_rate": 0.01,
    "seed": 42,
    "split": {"train": 0.7, "val": 0.15, "test": 0.15},
    "strategy": "stratified",
    "target_accuracy": None,
}

RECOMMENDATION_TABLE: tuple[tuple[float, str, str, str], ...] = (
    (
        0.70,
        "check_labels",
        "Check labels and data quality first.",
        "Accuracy is far below target. Re-read the labelling guideline, inspect a random "
        "sample of 50 images with their labels, and look for corrupt or duplicated files.",
    ),
    (
        0.90,
        "add_data",
        "Add and diversify the training data.",
        "The model learned something but not enough. Collect more images for the weakest "
        "class and cover lighting, camera and location variety before enlarging the model.",
    ),
    (
        1.01,
        "regularise",
        "Regularise and tune before collecting more.",
        "You are close. Add augmentation, weight decay or early stopping, and close the "
        "train/validation gap before spending more annotation time.",
    ),
)


def recommend_next_step(accuracy: float, target: float) -> dict[str, str]:
    """Look up the handbook's loop-back advice for a missed target.

    The ratio ``accuracy / target`` selects the advice band:

    * below 0.70 - check labels and data quality;
    * below 0.90 - add and diversify data;
    * otherwise - regularise and tune.

    Args:
        accuracy: Validation accuracy between 0 and 1.
        target: Canvas target between 0 and 1.

    Returns:
        Dictionary with ``action``, ``headline`` and ``detail``.
    """
    if target <= 0:
        raise ValueError("target must be greater than 0")
    ratio = accuracy / target
    for bound, action, headline, detail in RECOMMENDATION_TABLE:
        if ratio < bound:
            return {"action": action, "headline": headline, "detail": detail}
    return {
        "action": "regularise",
        "headline": "Regularise and tune before collecting more.",
        "detail": "The model is close to target. Tighten the gap between training and validation.",
    }


@dataclass
class PipelineContext:
    """Mutable state passed from stage to stage.

    Attributes:
        run_dir: Folder for this run.
        config: Resolved configuration.
        canvas: Parsed problem canvas.
        target_accuracy: Target the validation accuracy must reach.
        state: Free-form values such as file lists and metrics.
    """

    run_dir: Path
    config: dict[str, Any]
    canvas: dict[str, Any]
    target_accuracy: float
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class StageResult:
    """One executed (or skipped) stage.

    Attributes:
        name: Stage name from :data:`STAGE_NAMES`.
        status: ``done``, ``skipped`` or ``failed``.
        inputs: Names of consumed artefacts.
        outputs: Names of produced artefacts.
        seconds: Wall-clock duration.
        detail: Stage-specific facts for the manifest.
        error: Error message when the stage failed.
    """

    name: str
    status: str
    inputs: list[str]
    outputs: list[str]
    seconds: float
    detail: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly record."""
        return {
            "name": self.name,
            "status": self.status,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "seconds": round(self.seconds, 3),
            "detail": self.detail,
            "error": self.error,
        }


@dataclass
class PipelineResult:
    """Everything a caller needs to inspect one pipeline run.

    Attributes:
        run_dir: Run folder.
        stages: Stage results in lifecycle order.
        metrics: Validation and test metrics.
        stopped: True when the target was missed and later stages were skipped.
        recommendation: Loop-back advice, empty when the target was met.
        manifest_path: Path of ``artifacts.json``.
        lifecycle_path: Path of ``lifecycle.md``.
    """

    run_dir: Path
    stages: list[StageResult]
    metrics: dict[str, Any]
    stopped: bool
    recommendation: dict[str, str]
    manifest_path: Path
    lifecycle_path: Path


def _copy_images(
    labels: list[dict[str, Any]],
    source_root: Path,
    destination: Path,
    split_filter: str | None = None,
) -> int:
    """Copy labelled images into ``destination/<split>/<label>/``.

    Args:
        labels: Rows with ``file``, ``label`` and ``split`` keys.
        source_root: Folder that relative ``file`` paths are resolved against.
        destination: Dataset root.
        split_filter: Optional split to copy; ``None`` copies everything.

    Returns:
        Number of copied files.
    """
    copied = 0
    for row in labels:
        if split_filter is not None and row["split"] != split_filter:
            continue
        target_folder = destination / row["split"] / row["label"]
        target_folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / row["file"], target_folder / Path(row["file"]).name)
        copied += 1
    return copied


def _stage_define(context: PipelineContext) -> dict[str, Any]:
    """Stage 1: turn the canvas into a shared markdown artefact."""
    check = validate_canvas(context.canvas)
    if not check.ok:
        raise ValueError("Canvas is invalid: " + "; ".join(check.errors))
    markdown = render_markdown(context.canvas, check)
    (context.run_dir / "problem_canvas.md").write_text(markdown, encoding="utf-8")
    save_json(context.run_dir / "problem_canvas.json", context.canvas)
    return {"task_type": context.canvas.get("task_type"), "target": context.target_accuracy}


def _stage_collect(context: PipelineContext) -> dict[str, Any]:
    """Stage 2: create a tiny synthetic collection and write labels.csv."""
    classes = list(context.config["classes"])
    per_class = int(context.config["per_class"])
    size = int(context.config["image_size"])
    seed = int(context.config["seed"])
    source_dir = context.run_dir / "source"
    make_synthetic_imagefolder(
        source_dir,
        classes=classes,
        per_class=per_class,
        size=size,
        seed=seed,
    )
    raw = context.run_dir / "raw"
    rows: list[dict[str, Any]] = []
    counter = 0
    for split in ("train", "val", "test"):
        for image in sorted((source_dir / split).rglob("*.png")):
            class_name = image.parent.name
            target_folder = raw / class_name
            target_folder.mkdir(parents=True, exist_ok=True)
            name = f"{split}_{image.name}"
            shutil.copy2(image, target_folder / name)
            rows.append(
                {
                    "file": (Path("raw") / class_name / name).as_posix(),
                    "label": class_name,
                    "source": "synthetic",
                    "date": datetime.now(timezone.utc).date().isoformat(),
                    "camera": f"cam_{counter % 3}",
                    "annotator": "generator",
                    "group": f"image_{counter:03d}",
                    "original_split": split,
                }
            )
            counter += 1
    import pandas as pd

    frame = pd.DataFrame(rows)
    frame.to_csv(context.run_dir / "labels.csv", index=False)
    context.state["labels"] = frame
    return {
        "images": len(rows),
        "classes": classes,
        "per_class": per_class,
        "source": "labkit.make_synthetic_imagefolder",
    }


def _stage_prepare(context: PipelineContext) -> dict[str, Any]:
    """Stage 3: split without leakage and materialise the dataset folders."""
    frame = context.state["labels"]
    planned, reason = plan_split(
        frame,
        strategy=str(context.config["strategy"]),
        fractions=context.config["split"],
        seed=int(context.config["seed"]),
    )
    leakage = check_leakage(planned, group_column="group", raise_on_error=False)
    if leakage["overlap_files"] or leakage["duplicate_files"]:
        raise ValueError("File leakage after splitting: " + ", ".join(leakage["overlap_files"][:5]))
    dataset_dir = context.run_dir / "dataset"
    for split in ("train", "val", "test"):
        target = dataset_dir / split
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
    copied = _copy_images(planned.to_dict("records"), context.run_dir, dataset_dir)

    planned.to_csv(context.run_dir / "splits.csv", index=False)
    summary = split_summary(planned)
    summary["reason"] = reason
    summary["leakage"] = leakage
    summary["copied"] = copied
    save_json(context.run_dir / "dataset_summary.json", summary)
    context.state["splits"] = planned
    return summary


def _tiny_cnn(num_classes: int) -> Any:
    """Build a small convolutional network for 32x32 synthetic images."""
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, num_classes),
    )


def _loader(dataset: Any, batch_size: int, shuffle: bool) -> Any:
    """Create a CPU-friendly DataLoader."""
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def _stage_build(context: PipelineContext) -> dict[str, Any]:
    """Stage 4: train the tiny model and save ``model.pt``."""
    import torch
    from torch import nn
    from torchvision import datasets, transforms

    set_seed(int(context.config["seed"]))
    device = get_device()
    size = int(context.config["image_size"])
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    dataset_dir = context.run_dir / "dataset"
    train_set = datasets.ImageFolder(dataset_dir / "train", transform=transform)
    val_set = datasets.ImageFolder(dataset_dir / "val", transform=transform)
    model = _tiny_cnn(len(train_set.classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(context.config["learning_rate"]))
    criterion = nn.CrossEntropyLoss()
    batch_size = min(int(context.config["batch_size"]), len(train_set))
    train_loader = _loader(train_set, batch_size, shuffle=True)
    from labkit import resolve_precision

    precision = resolve_precision("auto", device)
    scaler = precision.grad_scaler()

    started = time.perf_counter()
    history: list[dict[str, float]] = []
    for epoch in range(1, int(context.config["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        seen = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += len(targets)
        history.append(
            {
                "epoch": epoch,
                "loss": round(running_loss / max(seen, 1), 4),
                "train_accuracy": round(correct / max(seen, 1), 4),
            }
        )
        logger.info(
            "epoch %d loss %.4f train accuracy %.3f",
            epoch,
            history[-1]["loss"],
            history[-1]["train_accuracy"],
        )
    seconds = time.perf_counter() - started

    payload = {
        "state_dict": model.state_dict(),
        "classes": train_set.classes,
        "image_size": size,
    }
    torch.save(payload, context.run_dir / "model.pt")
    save_json(
        context.run_dir / "training_log.json",
        {"history": history, "seconds": round(seconds, 2), "device": str(device)},
    )
    context.state["model"] = model
    context.state["classes"] = train_set.classes
    context.state["val_set"] = val_set
    context.state["train_seconds"] = seconds
    return {
        "epochs": int(context.config["epochs"]),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "seconds": round(seconds, 2),
        "device": str(device),
    }


def _stage_evaluate(context: PipelineContext) -> dict[str, Any]:
    """Stage 5: measure validation and test accuracy."""
    import torch
    from torchvision import datasets, transforms

    device = get_device()
    size = int(context.config["image_size"])
    transform = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    dataset_dir = context.run_dir / "dataset"
    model = context.state["model"]
    model.eval()

    def accuracy(split: str) -> float:
        dataset = datasets.ImageFolder(dataset_dir / split, transform=transform)
        loader = _loader(dataset, int(context.config["batch_size"]), shuffle=False)
        correct = 0
        total = 0
        with torch.no_grad():
            for images, targets in loader:
                images, targets = images.to(device), targets.to(device)
                predictions = model(images).argmax(dim=1)
                correct += int((predictions == targets).sum().item())
                total += len(targets)
        return correct / max(total, 1)

    val_accuracy = accuracy("val")
    test_accuracy = accuracy("test")
    metrics = {
        "val_accuracy": round(val_accuracy, 4),
        "test_accuracy": round(test_accuracy, 4),
        "target_accuracy": context.target_accuracy,
        "train_seconds": round(float(context.state["train_seconds"]), 2),
        "meets_target": val_accuracy >= context.target_accuracy,
    }
    save_json(context.run_dir / "metrics.json", metrics)
    write_run_summary(
        context.run_dir,
        device=str(device),
        batch_size=int(context.config["batch_size"]),
        image_size=size,
        epochs=int(context.config["epochs"]),
        seconds=round(float(context.state["train_seconds"]), 2),
        metrics=metrics,
        config=context.config,
        extra={"pipeline": "blueprint", "stage": "evaluate"},
    )
    context.state["metrics"] = metrics
    return metrics


def _stage_deploy_stub(context: PipelineContext) -> dict[str, Any]:
    """Stage 6: describe the deployment contract without starting a server."""
    classes = context.state["classes"]
    contract = {
        "endpoint": "POST /predict",
        "input": "one RGB image, 224x224 resize on the service side",
        "output": {"label": classes[0], "confidence": 0.0},
        "classes": classes,
        "status": "stub only: no server is started by this module",
        "checks_before_launch": [
            "preprocessing matches training exactly",
            "model version and hash are recorded",
            "reject low-confidence predictions",
        ],
    }
    save_json(context.run_dir / "deploy_stub.json", contract)
    markdown = "\n".join(
        [
            "# Deploy stub",
            "",
            "This stage does **not** start a service. It fixes the contract that a real",
            "service must honour (Module 9 builds the working API).",
            "",
            f"- Endpoint: `{contract['endpoint']}`",
            f"- Classes: {', '.join(classes)}",
            "- Response: one label and a confidence between 0 and 1",
            "- Preprocessing must be identical to evaluation preprocessing.",
            "",
            "Checklist before launch:",
            "",
            *[f"- {item}" for item in contract["checks_before_launch"]],
            "",
        ]
    )
    (context.run_dir / "deploy_stub.md").write_text(markdown, encoding="utf-8")
    return contract


def _stage_monitor_stub(context: PipelineContext) -> dict[str, Any]:
    """Stage 7: write the monitoring plan that closes the loop."""
    plan = {
        "status": "stub only: no dashboard or alerting is started",
        "weekly": [
            "share of predictions per class",
            "mean brightness and sharpness of incoming images",
            "share of low-confidence rejections",
        ],
        "monthly": [
            "accuracy on 100 freshly labelled images",
            "training-versus-production input drift",
        ],
        "alert_rules": [
            "class share moves more than 10 percentage points",
            "accuracy on the labelled sample drops 5 points below the canvas target",
            "more than 20 percent of images are rejected for low confidence",
        ],
        "loop_back": "If an alert fires, return to prepare (data) or define (problem).",
    }
    save_json(context.run_dir / "monitoring_plan.json", plan)
    markdown = "\n".join(
        [
            "# Monitor stub",
            "",
            "Deployment is the start of monitoring, not the end of the project.",
            "",
            "## Weekly checks",
            "",
            *[f"- {item}" for item in plan["weekly"]],
            "",
            "## Monthly checks",
            "",
            *[f"- {item}" for item in plan["monthly"]],
            "",
            "## Alerts",
            "",
            *[f"- {item}" for item in plan["alert_rules"]],
            "",
            f"**Loop back:** {plan['loop_back']}",
            "",
        ]
    )
    (context.run_dir / "monitor_stub.md").write_text(markdown, encoding="utf-8")
    return plan


STAGE_FUNCTIONS: dict[str, Callable[[PipelineContext], dict[str, Any]]] = {
    "define": _stage_define,
    "collect": _stage_collect,
    "prepare": _stage_prepare,
    "build": _stage_build,
    "evaluate": _stage_evaluate,
    "deploy-stub": _stage_deploy_stub,
    "monitor-stub": _stage_monitor_stub,
}


def _mermaid(stages: list[StageResult], recommendation: dict[str, str]) -> str:
    """Build the lifecycle mermaid diagram with stage statuses."""
    status = {stage.name: stage.status for stage in stages}
    labels = {
        "define": "1 Define",
        "collect": "2 Collect",
        "prepare": "3 Prepare",
        "build": "4 Build",
        "evaluate": "5 Evaluate",
        "deploy-stub": "6 Deploy",
        "monitor-stub": "7 Monitor",
    }
    identifiers = {
        "define": "define",
        "collect": "collect",
        "prepare": "prepare",
        "build": "build",
        "evaluate": "evaluate",
        "deploy-stub": "deploy_stub",
        "monitor-stub": "monitor_stub",
    }
    lines = ["```mermaid", "flowchart LR"]
    for name in STAGE_NAMES:
        mark = status.get(name, "pending")
        lines.append(f'    {identifiers[name]}["{labels[name]}<br/>{mark}"]')
    for left, right in zip(STAGE_NAMES[:-1], STAGE_NAMES[1:], strict=False):
        if status.get(right) in {"skipped", "pending"}:
            lines.append(f"    {identifiers[left]} -.-> {identifiers[right]}")
        else:
            lines.append(f"    {identifiers[left]} --> {identifiers[right]}")
    if recommendation:
        action = recommendation["action"].replace("_", " ")
        lines.append(f'    evaluate -.->|"accuracy below target: {action}"| collect')
    lines.append("    classDef done fill:#d9ead3,stroke:#38761d;")
    lines.append("    classDef skipped fill:#f4cccc,stroke:#990000;")
    if status:
        done = [identifiers[name] for name in STAGE_NAMES if status.get(name) == "done"]
        skipped = [identifiers[name] for name in STAGE_NAMES if status.get(name) == "skipped"]
        if done:
            lines.append(f"    class {','.join(done)} done;")
        if skipped:
            lines.append(f"    class {','.join(skipped)} skipped;")
    lines.append("```")
    return "\n".join(lines)


def _render_lifecycle(
    context: PipelineContext,
    stages: list[StageResult],
    recommendation: dict[str, str],
) -> str:
    """Write ``lifecycle.md`` with the stage table and mermaid diagram."""
    status = "stopped for review" if recommendation else "complete"
    lines = [
        "# Lifecycle of this run",
        "",
        f"**Status:** {status}  ",
        f"**Target accuracy:** {context.target_accuracy:.2f}  ",
        f"**Run folder:** `{context.run_dir.name}`",
        "",
        _mermaid(stages, recommendation),
        "",
        "## Stage artefacts",
        "",
        "| Stage | Status | Consumes | Produces | Seconds |",
        "|---|---|---|---|---|",
    ]
    for stage in stages:
        lines.append(
            f"| {stage.name} | {stage.status} | {', '.join(stage.inputs)} | "
            f"{', '.join(stage.outputs)} | {stage.seconds:.2f} |"
        )
    if recommendation:
        lines += [
            "",
            "## Loop back",
            "",
            f"**{recommendation['headline']}**",
            "",
            recommendation["detail"],
            "",
            "Evaluation sent the project back to the data stage. That is the normal",
            "lifecycle, not a failure.",
        ]
    else:
        lines += [
            "",
            "## Next",
            "",
            "The model met the canvas target on validation data. The next fair check is",
            "the test split, opened once, followed by a real deployment in Module 9.",
        ]
    lines.append("")
    text = "\n".join(lines)
    (context.run_dir / "lifecycle.md").write_text(text, encoding="utf-8")
    return text


class Pipeline:
    """Seven-stage lifecycle runner.

    Args:
        config: Resolved configuration; missing keys fall back to
            :data:`DEFAULT_CONFIG`.
        run_dir: Explicit run folder. When omitted a timestamped folder is
            created below ``output_root``.

    Example:
        >>> pipeline = Pipeline({"canvas": "configs/canvas_invoice.yaml"})
        >>> result = pipeline.run()  # doctest: +SKIP
    """

    def __init__(self, config: dict[str, Any], run_dir: str | Path) -> None:
        self.config = dict(DEFAULT_CONFIG)
        self.config.update(config)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_canvas(self) -> dict[str, Any]:
        """Load the canvas path from the config, resolving module-relative paths."""
        raw = Path(str(self.config["canvas"]))
        candidates = [raw]
        if not raw.is_absolute():
            candidates.append(Path(__file__).resolve().parents[2] / raw)
        for candidate in candidates:
            if candidate.exists():
                return load_canvas(candidate)
        raise FileNotFoundError(f"Canvas not found: {raw}")

    def run(self) -> PipelineResult:
        """Execute the lifecycle and write manifest plus lifecycle note.

        Returns:
            A :class:`PipelineResult`.
        """
        canvas = self._resolve_canvas()
        target = self.config.get("target_accuracy")
        if target is None:
            target = float((canvas.get("metric") or {}).get("target", 0.0))
        target = float(target)
        if not 0 < target <= 1:
            raise ValueError("target_accuracy must be greater than 0 and at most 1")

        inputs_dir = self.run_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        save_json(inputs_dir / "config.json", self.config)
        save_json(inputs_dir / "canvas.json", canvas)

        context = PipelineContext(
            run_dir=self.run_dir,
            config=self.config,
            canvas=canvas,
            target_accuracy=target,
        )
        stages: list[StageResult] = []
        recommendation: dict[str, str] = {}
        stopped = False

        for name in STAGE_NAMES:
            if stopped:
                stages.append(
                    StageResult(
                        name=name,
                        status="skipped",
                        inputs=list(STAGE_INPUTS[name]),
                        outputs=list(STAGE_OUTPUTS[name]),
                        seconds=0.0,
                        detail={"reason": "pipeline stopped after evaluate"},
                    )
                )
                continue
            started = time.perf_counter()
            logger.info("Stage %s: start", name)
            try:
                detail = STAGE_FUNCTIONS[name](context)
                status = "done"
            except Exception as exc:  # noqa: BLE001 - recorded, then re-raised below
                stages.append(
                    StageResult(
                        name=name,
                        status="failed",
                        inputs=list(STAGE_INPUTS[name]),
                        outputs=list(STAGE_OUTPUTS[name]),
                        seconds=time.perf_counter() - started,
                        detail={},
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                logger.exception("Stage %s failed", name)
                _render_lifecycle(context, stages, recommendation)
                manifest = build_manifest(
                    self.run_dir,
                    config=self.config,
                    stages=[stage.as_dict() for stage in stages],
                    metrics=context.state.get("metrics", {}),
                    extra={"status": "failed", "failed_stage": name},
                )
                manifest_path = write_manifest(self.run_dir, manifest)
                raise
            else:
                stages.append(
                    StageResult(
                        name=name,
                        status=status,
                        inputs=list(STAGE_INPUTS[name]),
                        outputs=list(STAGE_OUTPUTS[name]),
                        seconds=time.perf_counter() - started,
                        detail=detail,
                    )
                )
                logger.info("Stage %s: %s in %.2fs", name, status, stages[-1].seconds)

            if name == "evaluate":
                metrics = context.state["metrics"]
                if metrics["val_accuracy"] < target:
                    recommendation = recommend_next_step(metrics["val_accuracy"], target)
                    stopped = True
                    logger.warning(
                        "Validation accuracy %.3f is below target %.2f: %s",
                        metrics["val_accuracy"],
                        target,
                        recommendation["headline"],
                    )

        metrics = context.state.get("metrics", {})
        _render_lifecycle(context, stages, recommendation)
        save_json(
            self.run_dir / "recommendation.json",
            {
                "stopped": stopped,
                "recommendation": recommendation,
                "metric": "val_accuracy",
                "value": metrics.get("val_accuracy"),
                "target": target,
            },
        )
        manifest = build_manifest(
            self.run_dir,
            config=self.config,
            stages=[stage.as_dict() for stage in stages],
            metrics=metrics,
            canvas_path=Path(str(self.config["canvas"]))
            if Path(str(self.config["canvas"])).exists()
            else None,
            extra={
                "status": "stopped" if stopped else "complete",
                "recommendation": recommendation,
                "lifecycle_seconds": round(sum(stage.seconds for stage in stages), 2),
            },
        )
        manifest_path = write_manifest(self.run_dir, manifest)
        return PipelineResult(
            run_dir=self.run_dir,
            stages=stages,
            metrics=metrics,
            stopped=stopped,
            recommendation=recommendation,
            manifest_path=manifest_path,
            lifecycle_path=self.run_dir / "lifecycle.md",
        )


def _timestamped_run_dir(output_root: str | Path) -> Path:
    """Create a unique ``run_<timestamp>`` folder below an output root."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    candidate = root / f"run_{stamp}"
    suffix = 1
    while candidate.exists():
        suffix += 1
        candidate = root / f"run_{stamp}_{suffix}"
    candidate.mkdir(parents=True)
    return candidate


def run_pipeline(
    config: dict[str, Any],
    output_root: str | Path = "outputs",
    run_dir: str | Path | None = None,
) -> PipelineResult:
    """Run the lifecycle with a config and a timestamped run folder.

    Args:
        config: Pipeline configuration.
        output_root: Folder that receives ``run_<timestamp>/``.
        run_dir: Explicit run folder; overrides ``output_root``.

    Returns:
        A :class:`PipelineResult`.
    """
    folder = Path(run_dir) if run_dir is not None else _timestamped_run_dir(output_root)
    return Pipeline(config, folder).run()


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a pipeline YAML config and merge it with defaults.

    Args:
        path: YAML file.

    Returns:
        Resolved configuration dictionary.
    """
    from labkit import load_yaml

    data = load_yaml(path)
    merged = dict(DEFAULT_CONFIG)
    merged.update(data)
    canvas = Path(str(merged["canvas"]))
    if not canvas.is_absolute() and not canvas.exists():
        module_root = Path(__file__).resolve().parents[2]
        merged["canvas"] = str(module_root / canvas)
    return merged


def smoke_config(module_root: str | Path | None = None) -> dict[str, Any]:
    """Return a fast, fully local configuration for the smoke command.

    Args:
        module_root: Module folder; inferred from this file when omitted.

    Returns:
        Configuration with a 0.5 target so the seven stages run end to end.
    """
    root = Path(module_root) if module_root is not None else Path(__file__).resolve().parents[2]
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "canvas": str(root / "configs" / "canvas_smoke.yaml"),
            "classes": ["cat", "dog"],
            "per_class": 20,
            "epochs": 2,
            "target_accuracy": 0.5,
        }
    )
    return config


def read_recommendation(run_dir: str | Path) -> dict[str, Any]:
    """Read ``recommendation.json`` from a finished run.

    Args:
        run_dir: Run folder.

    Returns:
        Parsed recommendation record.
    """
    with (Path(run_dir) / "recommendation.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "DEFAULT_CONFIG",
    "RECOMMENDATION_TABLE",
    "STAGE_FUNCTIONS",
    "STAGE_INPUTS",
    "STAGE_NAMES",
    "STAGE_OUTPUTS",
    "Pipeline",
    "PipelineContext",
    "PipelineResult",
    "StageResult",
    "load_config",
    "read_recommendation",
    "recommend_next_step",
    "run_pipeline",
    "smoke_config",
]
