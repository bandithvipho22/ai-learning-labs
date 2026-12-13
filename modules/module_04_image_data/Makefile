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
	$(PY) -m imgprep.cli smoke

run-all:
	$(PY) labs/lab_4_1_image_representation/pixel_lab.py
	$(PY) labs/lab_4_2_collection_labeling/build_dataset.py --smoke
	$(PY) labs/lab_4_3_cleaning_splitting/clean_demo.py
	$(PY) labs/lab_4_3_cleaning_splitting/split_demo.py
	$(PY) labs/lab_4_4_transforms_augmentation/transforms_lab.py
	$(PY) labs/lab_4_5_quality_checks/quality_demo.py

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache')]"
