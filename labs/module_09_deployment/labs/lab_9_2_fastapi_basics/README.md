# Lab 9.2 - Introduction to FastAPI

**Handbook:** Module 9, Lesson 9.2 (1 hour).

## Purpose

Build the smallest useful API: a health check, a path parameter, a validated
JSON echo, and automatic interactive documentation. Then call it from Python,
bash curl and PowerShell.

## Run

Terminal 1:

```bash
uv run python -m uvicorn minimal_app:app --app-dir labs/lab_9_2_fastapi_basics --port 8011 --reload
```

Terminal 2:

```bash
uv run python labs/lab_9_2_fastapi_basics/client_examples.py --base-url http://127.0.0.1:8011
```

Offline alternative: just run the client. It detects that no server is running,
uses `TestClient` and labels the fallback.

## What you should see

- `GET /health` -> `{"status": "ok", "service": "fastapi-basics"}`.
- `GET /hello/Ada` -> `{"message": "Hello, Ada"}`.
- `POST /echo` with `{"message": "hello", "repeat": 2}` ->
  `{"echoed": "hello hello", "repeat": 2, "length": 11}`.
- `POST /echo` with `repeat: 0` -> **422** validation error, automatically
  produced by Pydantic.
- <http://127.0.0.1:8011/docs> lists every endpoint with a **Try it out** button.
- The client prints four commands: Python, bash curl and PowerShell.

The status code is part of the contract: 200 success, 422 invalid body, 404
unknown path, 500 server fault.

## Exercises

1. **Easy.** Add `GET /version` returning the app version. Check that `/docs`
   updates without any extra code.
2. **Medium.** Add a `GET /hello` query parameter (`?name=Ada`) with a default
   and a maximum length. What status code does an over-long name return?
3. **Hard.** Add `POST /sum` accepting a list of numbers and returning the total,
   plus a test for an empty list and a non-numeric value.
