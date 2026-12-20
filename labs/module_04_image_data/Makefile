PY ?= uv run python
.PHONY: setup check-env smoke test lint notebooks clean

setup:
	uv sync --all-packages

check-env:
	$(PY) -c "from labkit import format_hardware; print(format_hardware())"

smoke:
	$(PY) -m pytest tests -q

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

notebooks:
	$(PY) -m pytest tests/test_notebooks.py -q

clean:
	$(PY) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', '.ruff_cache')]; [shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink() for p in pathlib.Path('outputs').glob('*') if p.name != '.gitkeep']"
