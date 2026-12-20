"""Minimal FastAPI app for Lesson 9.2.

Run from the module root::

    uvicorn app.minimal:app --reload --port 8011

Then open <http://127.0.0.1:8011/docs>.

Endpoints:

* ``GET /health`` - liveness.
* ``GET /hello/{name}`` - path parameter.
* ``POST /echo`` - validated JSON body, returns what it received.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.schemas import EchoRequest, EchoResponse

app = FastAPI(
    title="FastAPI basics",
    version="1.0.0",
    description="Three endpoints and automatic /docs for Lesson 9.2.",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Return a simple liveness answer and a service signature."""
    return {"status": "ok", "service": "fastapi-basics"}


@app.get("/hello/{name}")
def hello(name: str) -> dict[str, str]:
    """Greet a name from the path."""
    if not name.strip():
        raise HTTPException(status_code=400, detail="name must not be empty")
    return {"message": f"Hello, {name}"}


@app.post("/echo", response_model=EchoResponse)
def echo(payload: EchoRequest) -> EchoResponse:
    """Return the validated message, repeated the requested number of times."""
    text = " ".join([payload.message] * payload.repeat)
    return EchoResponse(echoed=text, repeat=payload.repeat, length=len(text))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.minimal:app", host="127.0.0.1", port=8011)
