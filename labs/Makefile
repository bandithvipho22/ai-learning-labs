PY ?= python

.PHONY: install test lint format audit preview clean-outputs smoke-all test-all lint-all

install:
	$(PY) -m pip install -e shared/

test:
	$(PY) -m pytest shared/tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff check --fix .
	$(PY) -m ruff format .

audit:
	$(PY) scripts/audit_repo.py

preview:
	$(PY) scripts/preview_outputs.py

clean-outputs:
	$(PY) scripts/clean_outputs.py

test-all:
	$(PY) scripts/run_all.py --target test

lint-all:
	$(PY) scripts/run_all.py --target lint

smoke-all:
	$(PY) scripts/run_all.py --target smoke
