"""Optional ONNX export with a parity check.

Run from the module root::

    python labs/lab_9_1_save_load/onnx_export.py --model-dir outputs/smoke_model

ONNX is an optional dependency. If PyTorch cannot export (usually because the
``onnx`` package is missing), the script prints the install command and exits
successfully so the rest of the module still works.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
for path in (MODULE_ROOT / "src",):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402
from serving.loading import load_model  # noqa: E402
from serving.preprocessing import build_eval_transform, to_rgb  # noqa: E402


def main() -> int:
    """Export the checkpoint to ONNX and compare one forward pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(MODULE_ROOT / "outputs" / "smoke_model"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from labkit.data import make_synthetic_image

    model_dir = Path(args.model_dir)
    meta = load_model(model_dir)[1]
    model = load_model(model_dir)[0]
    destination = Path(args.out) if args.out else model_dir / "model.onnx"
    example = build_eval_transform(meta["image_size"], meta["mean"], meta["std"])(
        to_rgb(make_synthetic_image(size=meta["image_size"], class_index=0, seed=1))
    ).unsqueeze(0)

    try:
        export_args = {
            "input_names": ["image"],
            "output_names": ["logits"],
            "dynamic_axes": {"image": {0: "batch"}, "logits": {0: "batch"}},
            "opset_version": 17,
        }
        try:
            torch.onnx.export(model, example, destination, dynamo=False, **export_args)
        except TypeError:
            # Older PyTorch versions do not expose the ``dynamo`` switch.
            torch.onnx.export(model, example, destination, **export_args)
    except (ImportError, ModuleNotFoundError, RuntimeError) as error:
        print(f"ONNX export skipped: {error}")
        print("Install it with: python -m pip install onnx onnxruntime")
        return 0

    print(f"Exported {destination}")
    with torch.inference_mode():
        expected = model(example).cpu().numpy()
    try:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
        actual = session.run(None, {"image": example.numpy()})[0]
        difference = float(np.abs(expected - actual).max())
        print(f"Max logit difference vs PyTorch: {difference:.6f}")
        if difference > 1e-3:
            print("WARNING: output differs by more than 1e-3; investigate before shipping.")
    except ImportError:
        print("onnxruntime is not installed; parity check skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
