PY ?= uv run python

.PHONY: install kernel jupyter notebooks check-gpu test lint format audit preview clean-outputs smoke-all test-all lint-all

install:
	uv sync --all-packages
	$(PY) scripts/register_kernel.py

kernel:
	$(PY) scripts/register_kernel.py

jupyter:
	uv run jupyter lab

notebooks:
	$(PY) scripts/run_notebooks.py

check-gpu:
	$(PY) -c "from labkit import format_hardware; print(format_hardware())"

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
