PY ?= uv run python
FULL_CONFIG ?= configs/smallcnn.yaml
.PHONY: setup setup-ci check-env smoke test lint verify verify-tests run-all all clean

setup:
	uv sync --all-packages

setup-ci:
	uv sync --all-packages

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

test:
	$(PY) -m pytest final_project/tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke: verify

verify:
	$(PY) scripts/verify_submission.py final_project

verify-tests:
	$(PY) scripts/verify_submission.py final_project --run-tests

all: run-all

run-all:
	$(PY) -c "import subprocess, sys; cmds=[['-m','src.data','--config','$(FULL_CONFIG)'],['-m','src.train','--config','$(FULL_CONFIG)'],['-m','src.tune','--config','$(FULL_CONFIG)','--trials','4'],['-m','src.evaluate','--config','$(FULL_CONFIG)']]; sys.exit(next((code for code in (subprocess.call([sys.executable, *cmd], cwd='final_project') for cmd in cmds) if code), 0))"

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('final_project/outputs', 'final_project/.pytest_cache', '.pytest_cache', '.ruff_cache')]"
