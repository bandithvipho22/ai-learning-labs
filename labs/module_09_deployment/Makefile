PY ?= uv run python
.PHONY: setup check-env smoke test lint notebooks serve clean

setup:
	uv sync --all-packages

check-env:
	$(PY) -c "from labkit import format_hardware; print(format_hardware())"

smoke:
	$(PY) -m serving.train --smoke
	$(PY) -m serving.smoke --model-dir outputs/smoke_model

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

notebooks:
	$(PY) -m pytest tests/test_notebooks.py -q

serve:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000

clean:
	$(PY) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('.pytest_cache', '.ruff_cache', 'data/smoke_dataset')]; [shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink() for p in pathlib.Path('outputs').glob('*') if p.name != '.gitkeep']"
