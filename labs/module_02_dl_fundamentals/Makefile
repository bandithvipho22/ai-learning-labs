PY ?= uv run python
.PHONY: setup setup-ci check-env smoke test lint run-all notebooks clean

setup:
	uv sync --all-packages

setup-ci:
	uv sync --all-packages

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke:
	$(PY) -m dlfund.cli smoke

notebooks:
	$(PY) ../scripts/run_notebooks.py --module module_02_dl_fundamentals

run-all:
	$(PY) labs/run_all.py

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
