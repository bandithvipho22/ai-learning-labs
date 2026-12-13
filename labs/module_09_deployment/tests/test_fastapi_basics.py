import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

MINIMAL_APP = (
    Path(__file__).resolve().parents[1] / "labs" / "lab_9_2_fastapi_basics" / "minimal_app.py"
)


@pytest.fixture(scope="module")
def basic_app():
    spec = importlib.util.spec_from_file_location("minimal_app", MINIMAL_APP)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with TestClient(module.app) as client:
        yield client


def test_health(basic_app) -> None:
    body = basic_app.get("/health").json()
    assert body == {"status": "ok", "service": "fastapi-basics"}


def test_hello_path_parameter(basic_app) -> None:
    response = basic_app.get("/hello/Ada")
    assert response.status_code == 200
    assert response.json() == {"message": "Hello, Ada"}


def test_docs(basic_app) -> None:
    assert basic_app.get("/docs").status_code == 200


def test_echo_round_trip(basic_app) -> None:
    response = basic_app.post("/echo", json={"message": "hello", "repeat": 2})
    assert response.status_code == 200
    body = response.json()
    assert body["echoed"] == "hello hello"
    assert body["repeat"] == 2
    assert body["length"] == len("hello hello")


def test_echo_validation_error(basic_app) -> None:
    assert basic_app.post("/echo", json={"repeat": 8}).status_code == 422
    assert basic_app.post("/echo", json={"message": "", "repeat": 1}).status_code == 422
    assert basic_app.post("/echo", json={"message": "ok", "repeat": 99}).status_code == 422
