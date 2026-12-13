PY ?= python
.PHONY: setup setup-ci check-env smoke test lint run-all clean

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
	$(PY) -m rai.cli smoke

run-all:
	$(PY) labs/lab_8_1_overfit_leakage/overfit_demo.py
	$(PY) labs/lab_8_1_overfit_leakage/regularisation_ablation.py --smoke
	$(PY) labs/lab_8_1_overfit_leakage/leakage_experiment.py
	$(PY) labs/lab_8_1_overfit_leakage/leak_checks.py
	$(PY) labs/lab_8_2_imbalance_bias/imbalance_experiment.py --smoke --fresh
	$(PY) labs/lab_8_2_imbalance_bias/slice_analysis.py --predictions outputs/imbalance_demo/predictions.csv --meta data/smoke/meta.csv --out outputs/lab_8_2
	$(PY) labs/lab_8_3_ethics_model_card/make_model_card.py
	$(PY) labs/lab_8_3_ethics_model_card/human_in_the_loop.py
	$(PY) labs/lab_8_3_ethics_model_card/strip_exif.py
	$(PY) -m rai.cli audit --run outputs/imbalance_demo --meta data/smoke/meta.csv --out reports
	$(PY) -m rai.cli checklist --config configs/checklist.yaml --out reports/checklist.md

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('outputs', '.pytest_cache', '.ruff_cache', 'data/smoke', 'data/leaky_demo', 'data/regularisation_smoke', 'data/regularisation', 'data/privacy_demo')]"
