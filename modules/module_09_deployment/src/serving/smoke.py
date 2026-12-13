"""Fast smoke test for the service: build a tiny model and call it in-process.

Run from the module root::

    python -m serving.smoke --model-dir outputs/smoke_model

The Makefile runs ``train_for_api.py --smoke`` first. If the folder is missing,
this script writes a random tiny checkpoint so the plumbing can still be checked;
it prints a warning so nobody mistakes that for a trained model.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
for path in (MODULE_ROOT / "src", MODULE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _image_bytes() -> bytes:
    """Return a small deterministic PNG."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (96, 96), (32, 78, 121))
    draw = ImageDraw.Draw(image)
    draw.ellipse((20, 20, 76, 76), fill=(230, 150, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _ensure_model(model_dir: Path) -> bool:
    """Create a random small model when the folder is missing.

    Returns:
        True when a new random checkpoint was written.
    """
    from serving.loading import SmallCNN, default_meta, save_model

    if (model_dir / "model.pt").exists() and (model_dir / "model_meta.json").exists():
        return False
    model = SmallCNN(num_classes=2)
    meta = default_meta(
        classes=["cat", "dog"],
        image_size=64,
        architecture="small_cnn",
        version="0.0.0-smoke",
        model_name="Smoke test classifier",
    )
    save_model(model, model_dir, meta)
    return True


def main() -> int:
    """Run health, docs and prediction checks with ``TestClient``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(MODULE_ROOT / "outputs" / "smoke_model"))
    parser.add_argument("--threshold", type=float, default=0.6)
    args = parser.parse_args()

    from app.main import create_app
    from fastapi.testclient import TestClient

    model_dir = Path(args.model_dir)
    random_model = _ensure_model(model_dir)
    if random_model:
        print("WARNING: no checkpoint found; wrote a random model for plumbing checks.")

    started = time.perf_counter()
    app = create_app(model_dir=model_dir, confidence_threshold=args.threshold)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200, health.text
        assert health.json()["model_loaded"] is True
        assert client.get("/docs").status_code == 200
        assert client.get("/model-info").status_code == 200

        files = {"file": ("smoke.png", _image_bytes(), "image/png")}
        prediction = client.post("/predict", files=files)
        assert prediction.status_code == 200, prediction.text
        body = prediction.json()
        assert body["label"] in {"cat", "dog", "uncertain"}
        assert 0.0 <= body["confidence"] <= 1.0
        assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
        assert prediction.headers.get("X-Process-Time-Ms") is not None

        bad = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
        assert bad.status_code == 415, bad.text

    elapsed = time.perf_counter() - started
    print("SMOKE PASS")
    print(f"  model:   {model_dir}")
    print(f"  label:   {body['label']} ({body['confidence']:.3f})")
    print(f"  seconds: {elapsed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
