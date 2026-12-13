"""Send one image to the full classifier API.

Start the service::

    uvicorn app.main:app --port 8000

Then run from the module root::

    python labs/lab_9_3_image_prediction_api/client_predict.py --image data/sample.png

With no ``--image`` the script generates a synthetic PNG. If the server is not
running, it falls back to ``TestClient`` with ``--model-dir`` so the call path can
still be demonstrated offline.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
for path in (MODULE_ROOT / "src", MODULE_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

CURL_BASH = """\
curl -X POST "http://127.0.0.1:8000/predict" \\
  -F "file=@cat.png;type=image/png"
"""

CURL_POWERSHELL = """\
curl.exe -X POST "http://127.0.0.1:8000/predict" `
  -F "file=@cat.png;type=image/png"
"""


def _load_image(path: str | None) -> tuple[bytes, str]:
    """Return image bytes and a filename."""
    if path:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"image not found: {source}")
        return source.read_bytes(), source.name

    from labkit.data import make_synthetic_image

    image = make_synthetic_image(size=96, class_index=1, seed=3)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), "synthetic.png"


def main() -> int:
    """POST one image and print the JSON prediction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--image", default=None)
    parser.add_argument("--model-dir", default=str(MODULE_ROOT / "outputs" / "smoke_model"))
    args = parser.parse_args()

    data, filename = _load_image(args.image)
    content_type = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "image/png"

    import requests

    base = args.base_url.rstrip("/")
    try:
        probe = requests.get(f"{base}/health", timeout=1.5)
        probe.raise_for_status()
        if "model_loaded" not in probe.json():
            raise ValueError("another service is listening on this port")
    except (requests.RequestException, ValueError):
        print("Server not reachable; using FastAPI TestClient (offline fallback).")
        from app.main import create_app
        from fastapi.testclient import TestClient

        model_dir = Path(args.model_dir)
        if not (model_dir / "model.pt").exists():
            print(f"No model at {model_dir}. Train it first:")
            print("  python labs/lab_9_1_save_load/train_for_api.py --smoke")
            return 2
        with TestClient(create_app(model_dir=model_dir)) as client:
            response = client.post("/predict", files={"file": (filename, data, content_type)})
    else:
        print(f"Calling {base}/predict with {filename}")
        response = requests.post(
            f"{base}/predict",
            files={"file": (filename, data, content_type)},
            timeout=30,
        )

    print(f"HTTP {response.status_code}")
    try:
        payload = response.json()
    except ValueError:
        print(response.text)
        return 1
    print(json.dumps(payload, indent=2))
    if response.status_code == 200:
        print(
            f"\nLabel: {payload['label']} | confidence: {payload['confidence']:.3f} "
            f"| uncertain: {payload['uncertain']}"
        )
    print("\nBash curl:\n" + CURL_BASH)
    print("PowerShell curl:\n" + CURL_POWERSHELL)
    return 0 if response.status_code == 200 else 1


if __name__ == "__main__":
    raise SystemExit(main())
