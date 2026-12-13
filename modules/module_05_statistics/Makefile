PY ?= python
.PHONY: setup setup-ci check-env smoke test lint run-all clean

setup:
	$(PY) -m pip install -r requirements.txt

setup-ci:
	$(PY) -m pip install -r requirements.txt

check-env:
	$(PY) -c "import numpy, pandas, scipy, matplotlib; from labkit import describe_hardware; print(describe_hardware())"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke:
	$(PY) -m imgstats.cli smoke

run-all:
	$(PY) labs/lab_5_1_descriptive_eda/eda.py --smoke
	$(PY) labs/lab_5_2_probability_distributions/distributions_lab.py
	$(PY) labs/lab_5_3_inferential_statistics/inference_lab.py

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
