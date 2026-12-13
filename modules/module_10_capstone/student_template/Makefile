PY ?= python
CONFIG ?= configs/smallcnn.yaml
SMOKE_CONFIG ?= configs/smoke.yaml
.PHONY: setup check-env data data-smoke train train-smoke tune tune-smoke evaluate evaluate-smoke serve test lint report report-smoke all all-smoke clean

setup:
	$(PY) -m pip install -r requirements.txt

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

data:
	$(PY) -m src.data --config $(CONFIG)

data-smoke:
	$(PY) -m src.data --config $(SMOKE_CONFIG) --smoke --force

train:
	$(PY) -m src.train --config $(CONFIG)

train-smoke:
	$(PY) -m src.train --config $(SMOKE_CONFIG) --smoke

tune:
	$(PY) -m src.tune --config $(CONFIG) --trials 4

tune-smoke:
	$(PY) -m src.tune --config $(SMOKE_CONFIG) --smoke --trials 4

evaluate:
	$(PY) -m src.evaluate --config $(CONFIG)

evaluate-smoke:
	$(PY) -m src.evaluate --config $(SMOKE_CONFIG) --smoke

serve:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

report:
	$(PY) -m src.evaluate --config $(CONFIG) --report-only

report-smoke:
	$(PY) -m src.evaluate --config $(SMOKE_CONFIG) --smoke --report-only

all: data train tune evaluate report

all-smoke: data-smoke train-smoke tune-smoke evaluate-smoke report-smoke

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
