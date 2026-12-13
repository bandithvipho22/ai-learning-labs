PY ?= python
.PHONY: setup setup-ci check-env smoke test lint run-all clean

setup:
	$(PY) -m pip install -r requirements.txt

setup-ci:
	$(PY) -m pip install -r requirements.txt

check-env:
	$(PY) -c "import torch, sklearn; from labkit import describe_hardware; print(describe_hardware())"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke:
	$(PY) -m evaltk.cli smoke

run-all:
	$(PY) labs/lab_7_1_metrics/metrics_lab.py
	$(PY) labs/lab_7_2_confusion_matrix/confusion_lab.py
	$(PY) labs/lab_7_3_error_analysis_comparison/error_analysis.py

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', 'reports', '.pytest_cache', '.ruff_cache')]"
