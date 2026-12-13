"""Inspect a checkpoint, reload it and confirm identical predictions.

Run from the module root::

    python labs/lab_9_1_save_load/inspect_checkpoint.py --model-dir outputs/smoke_model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
for path in (MODULE_ROOT / "src",):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402
from serving.loading import load_meta, load_model  # noqa: E402
from serving.predictor import Predictor  # noqa: E402
from serving.preprocessing import build_eval_transform, to_rgb  # noqa: E402


def main() -> int:
    """Print metadata, time inference and compare two independent loads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(MODULE_ROOT / "outputs" / "smoke_model"))
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()

    from labkit.data import make_synthetic_image

    model_dir = Path(args.model_dir)
    meta = load_meta(model_dir)
    print("Metadata")
    print(json.dumps(meta, indent=2)[:1200])

    checkpoint = model_dir / "model.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    print(f"\nCheckpoint tensors: {len(state)}; weights_only=True load succeeded")

    first, _, _ = load_model(model_dir)
    second, _, _ = load_model(model_dir)
    image = make_synthetic_image(size=meta["image_size"], class_index=1, seed=7)

    transform = build_eval_transform(meta["image_size"], meta["mean"], meta["std"])
    with torch.inference_mode():
        first_logits = first(transform(to_rgb(image)).unsqueeze(0))
        second_logits = second(transform(to_rgb(image)).unsqueeze(0))
    difference = float((first_logits - second_logits).abs().max())
    print(f"Max logit difference after reload: {difference:.8f}")
    if difference > 1e-6:
        raise SystemExit("reloaded model does not match the in-memory model")

    predictor = Predictor.from_model_dir(model_dir, confidence_threshold=args.threshold)
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        result = predictor.predict_one(image)
        timings.append((time.perf_counter() - started) * 1000.0)
    print("\nPrediction")
    print(json.dumps(result, indent=2))
    print(f"\nCPU inference: mean {sum(timings) / len(timings):.1f} ms, max {max(timings):.1f} ms")
    print("The reloaded model matches; the service can use this folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
