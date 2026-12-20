PY ?= uv run python

.PHONY: install jupyter check-gpu test lint format

install:
	uv sync --all-packages

jupyter:
	uv run jupyter lab

check-gpu:
	$(PY) -c "from labkit import format_hardware; print(format_hardware())"

test:
	$(PY) -m pytest shared/tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .
