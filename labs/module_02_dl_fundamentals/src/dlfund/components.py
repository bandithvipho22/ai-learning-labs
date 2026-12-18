"""Reusable Lab 2.2 helpers: single-neuron arithmetic, NumPy==PyTorch check and MLP training."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from labkit import ExperimentRun, set_seed, write_run_summary

from dlfund.count import count_parameters, format_parameter_table, parameter_table
from dlfund.data import OUTPUTS_DIR, make_arrays, make_loaders, resolve_data_root
from dlfund.models import build_model
from dlfund.numpy_nn import NeuronResult, NumpyMLP, forward_neuron
from dlfund.train import TrainResult, train_model
from dlfund.viz import (
    plot_activation_functions,
    plot_network_diagram,
    plot_training_curves,
)

HANDBOOK_INPUTS: tuple[float, float] = (0.5, 0.8)
HANDBOOK_WEIGHTS: tuple[float, float] = (0.4, 0.9)
HANDBOOK_BIAS: float = 0.1


@dataclass(frozen=True)
class ParityCheck:
    """Comparison of a NumPy MLP forward pass against the equivalent PyTorch module."""

    sizes: tuple[int, ...]
    inputs: np.ndarray
    numpy_output: np.ndarray
    torch_output: np.ndarray
    max_abs_diff: float

    @property
    def agrees(self) -> bool:
        """Return true when the outputs match within float32 precision."""
        return self.max_abs_diff < 1e-5


def compare_numpy_and_torch(
    sizes: tuple[int, ...] = (4, 6, 6, 3),
    seed: int = 7,
    activation: str = "relu",
) -> ParityCheck:
    """Run one batch through :class:`NumpyMLP` and its copied ``nn.Sequential`` twin."""
    network = NumpyMLP(sizes=sizes, activation=activation, seed=seed)
    rng = np.random.default_rng(seed + 1)
    inputs = (
        np.array(
            [
                [0.2, -0.4, 0.7, 1.0],
                [-1.0, 0.5, 0.0, 0.3],
            ],
            dtype=np.float64,
        )
        if sizes[0] == 4
        else rng.standard_normal((2, sizes[0]))
    )
    numpy_output = network.forward(inputs)
    torch_model = network.to_torch()
    torch_model.eval()
    with torch.inference_mode():
        torch_output = torch_model(torch.from_numpy(inputs).float()).numpy()
    diff = float(np.max(np.abs(numpy_output - torch_output)))
    return ParityCheck(
        sizes=tuple(sizes),
        inputs=inputs,
        numpy_output=numpy_output,
        torch_output=torch_output,
        max_abs_diff=diff,
    )


@dataclass(frozen=True)
class NetworkLabConfig:
    """Configuration for Lab 2.2's network inspection and training experiment."""

    smoke: bool = True
    per_class: int = 20
    image_size: int = 32
    batch_size: int = 16
    epochs: int = 2
    learning_rate: float = 5e-3
    seed: int = 11
    device: str | None = None
    precision: str = "auto"
    diagram_sizes: tuple[int, ...] = (16, 12, 8, 5)
    data_root: str | None = None
    save_checkpoint: bool = True


@dataclass
class NetworkLabResult:
    """Outputs of :func:`run_network_demo`."""

    config: NetworkLabConfig
    parity: ParityCheck
    parameter_rows: list[dict[str, Any]]
    total_parameters: int
    train_result: TrainResult
    run_dir: Path
    summary_path: Path
    activations_figure: Path
    diagram_figure: Path
    curves_figure: Path
    checkpoint_path: Path | None


def run_neuron_demo(
    *, out_dir: str | Path | None = None
) -> tuple[NeuronResult, NeuronResult, Path]:
    """Reproduce the handbook neuron (`z = 1.02`) and write the activation chart."""
    positive = forward_neuron(HANDBOOK_INPUTS, HANDBOOK_WEIGHTS, HANDBOOK_BIAS, activation="relu")
    negative = forward_neuron([-1.0, 2.0], [0.5, 0.0], -3.0, activation="relu")

    explicit = out_dir is not None
    config = {
        "inputs": list(HANDBOOK_INPUTS),
        "weights": list(HANDBOOK_WEIGHTS),
        "bias": HANDBOOK_BIAS,
        "activation": "relu",
    }
    run_cm = (
        ExperimentRun.at(out_dir, config=config, console=False)
        if explicit
        else ExperimentRun.create(
            OUTPUTS_DIR / "lab_2_2", config=config, tag="neuron", console=False
        )
    )
    with run_cm as run:
        figure = plot_activation_functions(run.figure_path("activations.png"))
        if explicit:
            shutil.copy2(figure, run.file_path("activations.png"))
        run.save_metrics(
            {
                "handbook_weighted_sum": round(positive.weighted_sum, 6),
                "handbook_relu_output": round(positive.output, 6),
                "negative_weighted_sum": round(negative.weighted_sum, 6),
                "negative_relu_output": round(negative.output, 6),
            }
        )
    return positive, negative, figure


def run_network_demo(
    config: NetworkLabConfig | None = None,
    *,
    out_dir: str | Path | None = None,
    tag: str | None = None,
    console: bool = False,
) -> NetworkLabResult:
    """Run the NumPy==PyTorch check, parameter count, short training and diagrams."""
    cfg = config or NetworkLabConfig()
    explicit = out_dir is not None
    run_cm = (
        ExperimentRun.at(out_dir, config=cfg, console=console)
        if explicit
        else ExperimentRun.create(
            OUTPUTS_DIR / "lab_2_2", config=cfg, tag=tag or "network", console=console
        )
    )

    with run_cm as run:
        parity = compare_numpy_and_torch()
        run.log("NumPy vs PyTorch max_abs_diff=%.2e agrees=%s", parity.max_abs_diff, parity.agrees)

        set_seed(cfg.seed)
        model = build_model("mlp", num_classes=5, image_size=cfg.image_size)
        param_rows = parameter_table(model)
        total_params = count_parameters(model)
        run.log(
            "\n%s",
            format_parameter_table(
                param_rows, title=f"MLP({cfg.image_size}x{cfg.image_size}x3 -> 256 -> 128 -> 5)"
            ),
        )

        data = make_arrays(
            data_root=resolve_data_root(cfg.data_root),
            smoke=cfg.smoke,
            per_class=cfg.per_class,
            image_size=cfg.image_size,
            seed=cfg.seed,
            download=not cfg.smoke,
        )
        train_loader, val_loader = make_loaders(data, batch_size=cfg.batch_size, seed=cfg.seed)
        ckpt_path = run.file_path("model.pth") if cfg.save_checkpoint else None
        result = train_model(
            model,
            train_loader,
            val_loader,
            epochs=cfg.epochs,
            learning_rate=cfg.learning_rate,
            device=cfg.device,
            precision=cfg.precision,
            seed=cfg.seed,
            checkpoint_path=ckpt_path,
        )

        summary_path = write_run_summary(
            run.path,
            device=result.device,
            gpu_name=torch.cuda.get_device_name(0) if result.device.startswith("cuda") else None,
            peak_memory_gb=result.peak_memory_gb,
            batch_size=cfg.batch_size,
            image_size=cfg.image_size,
            epochs=cfg.epochs,
            seconds=result.seconds,
            metrics={"val_accuracy": result.val_accuracy, "val_loss": result.val_loss},
            extra={
                "parameters": total_params,
                "architecture": "mlp",
                "precision": result.precision,
            },
        )
        activations_fig = plot_activation_functions(run.figure_path("activations.png"))
        curves_fig = plot_training_curves(
            result.history,
            run.figure_path("training_loss.png"),
            title="Lab 2.2 MLP training curves",
        )
        diagram_label = "-".join(str(s) for s in cfg.diagram_sizes)
        diagram_fig = plot_network_diagram(
            cfg.diagram_sizes,
            run.figure_path("network.png"),
            title=f"Example {diagram_label} network drawn to scale",
        )
        if explicit:
            shutil.copy2(activations_fig, run.file_path("activations.png"))
            shutil.copy2(diagram_fig, run.file_path("network.png"))

        run.save_metrics(
            {
                "numpy_torch_max_abs_diff": parity.max_abs_diff,
                "numpy_torch_agrees": parity.agrees,
                "parameters": total_params,
                "val_accuracy": result.val_accuracy,
                "val_loss": result.val_loss,
                "train_loss": result.train_loss,
                "seconds": result.seconds,
                "device": result.device,
                "precision": result.precision,
                "peak_memory_gb": result.peak_memory_gb,
                "history": result.history,
            }
        )

    return NetworkLabResult(
        config=cfg,
        parity=parity,
        parameter_rows=param_rows,
        total_parameters=total_params,
        train_result=result,
        run_dir=run.path,
        summary_path=summary_path,
        activations_figure=activations_fig,
        diagram_figure=diagram_fig,
        curves_figure=curves_fig,
        checkpoint_path=ckpt_path if ckpt_path and ckpt_path.is_file() else None,
    )
