PY ?= python
.PHONY: setup setup-ci check-env smoke test lint run-all notebooks clean

setup:
	$(PY) -m pip install -r requirements.txt

setup-ci:
	$(PY) -m pip install -r requirements.txt

check-env:
	$(PY) labs/lab_1_1_environment_setup/check_env.py

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke:
	$(PY) -m image_folder_inspector.cli smoke

run-all:
	$(PY) labs/run_all.py

notebooks:
	$(PY) labs/lab_1_3_coding_techniques/run_notebooks.py

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
