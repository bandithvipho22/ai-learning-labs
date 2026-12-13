PY ?= python
.PHONY: setup setup-ci check-env smoke test lint run-all clean

setup:
	$(PY) -m pip install -r requirements.txt

setup-ci:
	$(PY) -m pip install -r requirements.txt

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke:
	$(PY) -m cnnlab.cli smoke

run-all:
	$(PY) labs/run_all_labs.py

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
