"""Call the minimal API from Python and show curl equivalents.

Run from the module root while the server is running::

    uvicorn labs.lab_9_2_fastapi_basics.minimal_app:app --port 8001
    python labs/lab_9_2_fastapi_basics/client_examples.py --base-url http://127.0.0.1:8001

If the server is not running, the script falls back to ``TestClient`` so the
lesson still works offline. The fallback is clearly labelled.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
MINIMAL_APP = Path(__file__).resolve().parent / "minimal_app.py"

CURL_BASH = """\
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/hello/Ada
curl -X POST http://127.0.0.1:8001/echo \\
  -H "Content-Type: application/json" \\
  -d '{"message": "hello", "repeat": 2}'
"""

CURL_POWERSHELL = """\
Invoke-RestMethod http://127.0.0.1:8001/health
Invoke-RestMethod http://127.0.0.1:8001/hello/Ada
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8001/echo `
  -ContentType "application/json" -Body '{"message":"hello","repeat":2}'
"""


def _offline_client():
    """Load the minimal app by path and return a TestClient."""
    spec = importlib.util.spec_from_file_location("minimal_app", MINIMAL_APP)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {MINIMAL_APP}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from fastapi.testclient import TestClient

    return TestClient(module.app)


def main() -> int:
    """Call health, hello and echo, online or offline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()

    import requests

    online = True
    base = args.base_url.rstrip("/")
    try:
        probe = requests.get(f"{base}/health", timeout=1.5)
        probe.raise_for_status()
        if probe.json().get("service") != "fastapi-basics":
            raise ValueError("another service is listening on this port")
    except (requests.RequestException, ValueError):
        online = False
        print("Server not reachable; using FastAPI TestClient (offline fallback).")
        client = _offline_client()
        get = client.get

        def post(path, payload):
            return client.post(path, json=payload)

    else:
        print(f"Calling {base}")
        get = lambda path: requests.get(f"{base}{path}", timeout=10)  # noqa: E731

        def post(path, payload):
            return requests.post(f"{base}{path}", json=payload, timeout=10)

    health = get("/health")
    print(f"GET /health -> {health.status_code} {health.json()}")

    hello = get("/hello/Ada")
    print(f"GET /hello/Ada -> {hello.status_code} {hello.json()}")

    echo = post("/echo", {"message": "hello", "repeat": 2})
    print(f"POST /echo -> {echo.status_code} {json.dumps(echo.json())}")

    bad = post("/echo", {"repeat": 0})
    print(f"POST /echo (invalid) -> {bad.status_code} (validation error, as expected)")

    print("\nBash curl examples:\n" + CURL_BASH)
    print("PowerShell examples:\n" + CURL_POWERSHELL)
    if not online:
        print("Start the server yourself and rerun to exercise the real HTTP path.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
