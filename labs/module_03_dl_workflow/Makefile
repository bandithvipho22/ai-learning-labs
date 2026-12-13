PY ?= python
.PHONY: setup setup-ci check-env smoke test lint run-all clean

setup:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

setup-ci:
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install -e .

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke:
	$(PY) -m blueprint.cli smoke

run-all:
	$(PY) labs/lab_3_1_problem_definition/render_canvas.py
	$(PY) labs/lab_3_2_data_strategy/agreement_report.py
	$(PY) labs/lab_3_2_data_strategy/split_plan.py
	$(PY) labs/lab_3_3_lifecycle/run_pipeline.py

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
