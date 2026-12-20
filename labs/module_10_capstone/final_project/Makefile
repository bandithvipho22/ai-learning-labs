PY ?= uv run python
CONFIG ?= configs/smallcnn.yaml
.PHONY: setup check-env data train tune evaluate serve test lint report all clean

setup:
	uv sync --all-packages

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

data:
	$(PY) -m src.data --config $(CONFIG)

train:
	$(PY) -m src.train --config $(CONFIG)

tune:
	$(PY) -m src.tune --config $(CONFIG) --trials 4

evaluate:
	$(PY) -m src.evaluate --config $(CONFIG)

serve:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

report:
	$(PY) -m src.evaluate --report-only

all: data train tune evaluate report

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
