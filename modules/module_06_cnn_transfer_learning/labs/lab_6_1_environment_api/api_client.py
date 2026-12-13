"""Lab 6.1: a robust JSON API client with an offline fallback.

Try it without internet::

    python labs/lab_6_1_environment_api/api_client.py --offline

Or against the public httpbin service::

    python labs/lab_6_1_environment_api/api_client.py --url https://httpbin.org/get

The client always sets a timeout, retries temporary failures, turns HTTP status
codes into friendly messages and falls back to a recorded response so the lab
still teaches JSON parsing on a plane or behind a firewall.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import requests

MODULE_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = MODULE_ROOT / "configs" / "sample_api_response.json"
logger = logging.getLogger("api_client")


class APIError(RuntimeError):
    """A friendly error raised for network, status or JSON problems."""


class APIClient:
    """Small JSON client with timeout, retries and readable errors.

    Args:
        timeout: Seconds allowed for each request.
        retries: Extra attempts after the first failure.
        backoff: First retry delay in seconds; doubles each time.
        session: Optional ``requests.Session`` (useful for tests).
    """

    def __init__(
        self,
        timeout: float = 10.0,
        retries: int = 2,
        backoff: float = 0.5,
        session: requests.Session | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if retries < 0:
            raise ValueError("retries must be zero or positive")
        self.timeout = timeout
        self.retries = retries
        self.backoff = backoff
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "cnnlab-lab/1.0"})

    def get_json(self, url: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        """Fetch one URL and parse its JSON body.

        Args:
            url: Absolute URL.
            params: Optional query parameters.

        Returns:
            Parsed JSON object.

        Raises:
            APIError: For timeouts, connection errors, bad status codes or a
                body that is not valid JSON.
        """
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
            except requests.Timeout as exc:
                last_error = exc
                logger.warning("Request timed out (attempt %d/%d)", attempt + 1, self.retries + 1)
            except requests.RequestException as exc:
                last_error = exc
                logger.warning(
                    "Network error (attempt %d/%d): %s", attempt + 1, self.retries + 1, exc
                )
            else:
                status = response.status_code
                if status == 200:
                    try:
                        payload = response.json()
                    except ValueError as exc:
                        raise APIError(
                            f"The server replied 200 but the body was not JSON: {exc}"
                        ) from exc
                    if not isinstance(payload, dict):
                        raise APIError("Expected a JSON object at the top level")
                    return payload
                if status == 404:
                    raise APIError(f"Not found (404). Check the URL: {response.url}")
                if status in (408, 429) or 500 <= status < 600:
                    last_error = APIError(f"Temporary server problem (HTTP {status})")
                    logger.warning("%s; will retry if attempts remain", last_error)
                else:
                    raise APIError(
                        f"Request failed with HTTP {status}: {response.reason}. "
                        "4xx usually means the request itself is wrong."
                    )
            if attempt < self.retries:
                delay = self.backoff * (2**attempt)
                logger.info("Retrying in %.1f s", delay)
                time.sleep(delay)
        raise APIError(f"Could not reach {url} after {self.retries + 1} attempts: {last_error}")


def load_sample(path: str | Path = SAMPLE) -> dict[str, Any]:
    """Read the recorded response used when the network is unavailable.

    Args:
        path: JSON file path.

    Returns:
        Parsed sample response.

    Raises:
        APIError: If the sample file is missing or invalid.
    """
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise APIError(f"Cannot read the offline sample {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise APIError(f"The offline sample {source} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise APIError("The offline sample must contain a JSON object")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Robust JSON API client demo")
    parser.add_argument(
        "--url",
        default=os.environ.get("API_URL", "https://httpbin.org/get"),
        help="API URL (env: API_URL)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(os.environ.get("API_TIMEOUT", "10")),
        help="request timeout in seconds",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=int(os.environ.get("API_RETRIES", "2")),
        help="extra attempts after the first failure",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="skip the network and read the recorded sample response",
    )
    parser.add_argument(
        "--sample",
        default=str(SAMPLE),
        help="recorded JSON response for offline mode",
    )
    parser.add_argument("--verbose", action="store_true", help="show retry logs")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    used_offline = args.offline
    if args.offline:
        payload = load_sample(args.sample)
        print(f"OFFLINE mode: reading {args.sample}")
    else:
        client = APIClient(timeout=args.timeout, retries=args.retries)
        try:
            payload = client.get_json(args.url, params={"q": "cat"})
            print(f"GET {args.url} -> 200 OK")
        except APIError as exc:
            used_offline = True
            print(f"Network unavailable: {exc}")
            print(f"Falling back to the recorded response at {args.sample}")
            payload = load_sample(args.sample)

    query = payload.get("args", {}).get("q", "(no q value)")
    print(f"Parsed JSON keys : {sorted(payload)}")
    print(f"Echoed query q   : {query}")
    print(f"Source           : {'offline sample' if used_offline else 'live API'}")
    print("\nNever hard-code API keys. Read them from environment variables; see .env.example.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
