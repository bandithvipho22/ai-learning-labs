PY ?= python
SMOKE_CONFIG ?= configs/smoke.yaml
FULL_CONFIG ?= configs/smallcnn.yaml
.PHONY: setup setup-ci check-env smoke all-smoke test lint verify verify-tests run-all all clean

setup:
	$(PY) -m pip install -r requirements.txt

setup-ci:
	$(PY) -m pip install -r requirements.txt

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

smoke: all-smoke

all-smoke:
	$(PY) -c "import subprocess, sys; cmds=[['-m','src.data','--config','$(SMOKE_CONFIG)','--smoke','--force'],['-m','src.train','--config','$(SMOKE_CONFIG)','--smoke'],['-m','src.tune','--config','$(SMOKE_CONFIG)','--smoke','--trials','4'],['-m','src.evaluate','--config','$(SMOKE_CONFIG)','--smoke'],['-m','src.evaluate','--config','$(SMOKE_CONFIG)','--smoke','--report-only']]; sys.exit(next((code for code in (subprocess.call([sys.executable, *cmd], cwd='reference_project') for cmd in cmds) if code), 0))"

test:
	$(PY) -m pytest reference_project/tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

verify:
	$(PY) scripts/verify_submission.py reference_project

verify-tests:
	$(PY) scripts/verify_submission.py reference_project --run-tests

all: run-all

run-all:
	$(PY) -c "import subprocess, sys; cmds=[['-m','src.data','--config','$(FULL_CONFIG)'],['-m','src.train','--config','$(FULL_CONFIG)'],['-m','src.tune','--config','$(FULL_CONFIG)','--trials','4'],['-m','src.evaluate','--config','$(FULL_CONFIG)']]; sys.exit(next((code for code in (subprocess.call([sys.executable, *cmd], cwd='reference_project') for cmd in cmds) if code), 0))"

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('reference_project/outputs', 'reference_project/.pytest_cache', '.pytest_cache', '.ruff_cache')]"
