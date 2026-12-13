PY ?= python
.PHONY: setup setup-ci check-env smoke test lint serve run-all clean

setup:
	$(PY) -m pip install -r requirements.txt

setup-ci:
	$(PY) -m pip install -r requirements.txt

check-env:
	$(PY) -c "import torch; from labkit import describe_hardware; print(describe_hardware())"

test:
	$(PY) -m pytest tests -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

smoke:
	$(PY) labs/lab_9_1_save_load/train_for_api.py --smoke
	$(PY) -m serving.smoke --model-dir outputs/smoke_model

serve:
	$(PY) -m uvicorn app.main:app --host 127.0.0.1 --port 8000

run-all:
	$(PY) labs/lab_9_1_save_load/train_for_api.py --smoke
	$(PY) labs/lab_9_1_save_load/inspect_checkpoint.py --model-dir outputs/smoke_model
	$(PY) labs/lab_9_2_fastapi_basics/client_examples.py
	$(PY) labs/lab_9_3_image_prediction_api/client_predict.py --model-dir outputs/smoke_model
	$(PY) -m pytest tests -q

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache', 'data/smoke_dataset')]"
