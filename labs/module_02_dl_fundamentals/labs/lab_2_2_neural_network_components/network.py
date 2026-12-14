"""Lab 2.2 - a two-hidden-layer MLP in NumPy, checked against PyTorch.

The script:

1. runs a forward pass through a small NumPy network,
2. copies the same weights into ``torch.nn.Sequential`` and checks the outputs
   match,
3. prints the PyTorch model's parameters layer by layer,
4. trains a small MLP for two epochs on synthetic images,
5. draws a network diagram to scale and writes a run summary.

Run from the module folder with
``python labs/lab_2_2_neural_network_components/network.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dlfund.count import count_parameters, format_parameter_table, parameter_table  # noqa: E402
from dlfund.data import make_arrays, make_loaders  # noqa: E402
from dlfund.models import build_model  # noqa: E402
from dlfund.numpy_nn import NumpyMLP  # noqa: E402
from dlfund.train import train_model  # noqa: E402
from dlfund.viz import plot_network_diagram  # noqa: E402
from labkit import write_run_summary  # noqa: E402


def numpy_vs_torch() -> float:
    """Compare a NumPy forward pass with the equivalent copied PyTorch module.

    Returns:
        Maximum absolute difference between the two outputs.
    """
    network = NumpyMLP(sizes=(4, 6, 6, 3), seed=7)
    x = np.array(
        [
            [0.2, -0.4, 0.7, 1.0],
            [-1.0, 0.5, 0.0, 0.3],
        ],
        dtype=np.float64,
    )
    numpy_output = network.forward(x)

    torch_model = network.to_torch()
    torch_model.eval()
    with torch.inference_mode():
        torch_output = torch_model(torch.from_numpy(x).float()).numpy()
    difference = float(np.max(np.abs(numpy_output - torch_output)))
    print("NumPy output:\n", np.round(numpy_output, 5))
    print("PyTorch output:\n", np.round(torch_output, 5))
    print(f"Maximum absolute difference: {difference:.2e}")
    return difference


def main() -> int:
    """Run the equality check, parameter table, short training and diagram."""
    print("== 1. NumPy forward pass versus PyTorch ==")
    difference = numpy_vs_torch()
    print("Forward passes agree:", bool(difference < 1e-5))

    print("\n== 2. PyTorch MLP parameters per layer ==")
    model = build_model("mlp", num_classes=5, image_size=32)
    print(format_parameter_table(parameter_table(model), title="MLP(32x32x3 -> 256 -> 128 -> 5)"))

    print("\n== 3. Short training run (synthetic data) ==")
    data = make_arrays(smoke=True, per_class=20, image_size=32, seed=11)
    train_loader, val_loader = make_loaders(data, batch_size=16, seed=11)
    result = train_model(model, train_loader, val_loader, epochs=2, learning_rate=5e-3, seed=11)
    print(
        f"device={result.device}, seconds={result.seconds:.2f}, val_acc={result.val_accuracy:.1%}"
    )
    for row in result.history:
        print(
            f"  epoch {int(row['epoch'])}: train {row['train_loss']:.3f}, "
            f"val {row['val_loss']:.3f}, acc {row['val_accuracy']:.1%}"
        )

    run_dir = MODULE_ROOT / "outputs" / "lab_2_2"
    summary_path = write_run_summary(
        run_dir,
        device=result.device,
        gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        peak_memory_gb=result.peak_memory_gb,
        batch_size=16,
        image_size=32,
        epochs=2,
        seconds=result.seconds,
        metrics={"val_accuracy": result.val_accuracy, "val_loss": result.val_loss},
        extra={"parameters": count_parameters(model), "architecture": "mlp"},
    )

    print("\n== 4. Network diagram ==")
    diagram = plot_network_diagram(
        [16, 12, 8, 5],
        run_dir / "network.png",
        title="Example 16-12-8-5 network drawn to scale",
    )
    print("Run summary:", summary_path)
    print("Network diagram:", diagram)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
