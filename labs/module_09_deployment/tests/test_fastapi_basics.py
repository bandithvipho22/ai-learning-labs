import pytest
from fastapi.testclient import TestClient

from app.minimal import app


@pytest.fixture(scope="module")
def basic_app():
    with TestClient(app) as client:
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
