"""Measure p50 and p95 latency with concurrent requests.

Start the API first::

    uvicorn app.main:app --port 8000

Then from the module root::

    python labs/lab_9_4_testing_validation/load_test.py --requests 40 --concurrency 5

The script uses ``httpx.AsyncClient`` with a semaphore. It reports p50, p95,
mean, maximum, error count and throughput. Use a realistic image from the pilot;
the default synthetic PNG is only for plumbing.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import time
from pathlib import Path

import httpx
import numpy as np


def _image_bytes(path: str | None) -> tuple[bytes, str, str]:
    """Return image bytes, filename and content type."""
    if path:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"image not found: {source}")
        content_type = "image/jpeg" if source.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
        return source.read_bytes(), source.name, content_type

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (160, 160), (32, 78, 121))
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 30, 130, 130), fill=(200, 140, 60))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue(), "load-test.png", "image/png"


async def _one_request(
    client: httpx.AsyncClient,
    url: str,
    data: bytes,
    filename: str,
    content_type: str,
    semaphore: asyncio.Semaphore,
) -> tuple[float, int]:
    """Send one request and return latency in milliseconds and status."""
    async with semaphore:
        started = time.perf_counter()
        response = await client.post(
            url,
            files={"file": (filename, data, content_type)},
            timeout=30.0,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return elapsed_ms, response.status_code


async def run(args: argparse.Namespace) -> int:
    """Execute the load test and print the percentile table."""
    data, filename, content_type = _image_bytes(args.image)
    url = args.base_url.rstrip("/") + "/predict"
    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.perf_counter()
    async with httpx.AsyncClient() as client:
        try:
            health = await client.get(args.base_url.rstrip("/") + "/health", timeout=3.0)
            if health.status_code != 200:
                print(f"Health check returned {health.status_code}: {health.text}")
                return 2
        except httpx.HTTPError as error:
            print(f"Cannot reach {args.base_url}: {error}")
            print("Start the server first: uvicorn app.main:app --port 8000")
            return 2
        results = await asyncio.gather(
            *[
                _one_request(client, url, data, filename, content_type, semaphore)
                for _ in range(args.requests)
            ]
        )

    elapsed = time.perf_counter() - started
    latencies = np.asarray([row[0] for row in results], dtype=float)
    errors = sum(1 for row in results if row[1] != 200)
    summary = {
        "requests": args.requests,
        "concurrency": args.concurrency,
        "errors": errors,
        "success_rate": round(1.0 - errors / args.requests, 4),
        "throughput_rps": round(args.requests / elapsed, 2),
        "mean_ms": round(float(latencies.mean()), 2),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "max_ms": round(float(latencies.max()), 2),
        "wall_seconds": round(elapsed, 2),
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        destination = Path(args.out)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved {destination}")
    if args.max_p95_ms and summary["p95_ms"] > args.max_p95_ms:
        print(f"FAIL: p95 {summary['p95_ms']} ms exceeds budget {args.max_p95_ms} ms")
        return 1
    if errors:
        print(f"FAIL: {errors} request(s) did not return 200")
        return 1
    return 0


def main() -> int:
    """Parse arguments and run the async load test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--image", default=None)
    parser.add_argument("--max-p95-ms", type=float, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1:
        parser.error("--requests and --concurrency must be positive")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
