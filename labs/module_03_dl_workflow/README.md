# Module 3 — Deep Learning Development Workflow

Turn a business question into a validated five-box problem canvas, a measured
labelling process, a leakage-free split plan, and a seven-stage lifecycle
pipeline whose artefacts are hashed and reproducible (`blueprint` package + three notebooks).

## Learning Objectives

- Validate a five-box problem canvas and check it against the SMART criteria.
- Compute percent agreement and Cohen's kappa, plan leakage-safe splits (`random`, `stratified`, `group`, `time`), and check data readiness.
- Execute the seven-stage lifecycle (`define -> collect -> prepare -> build -> evaluate -> deploy-stub -> monitor-stub`), verify SHA-256 manifests, and inspect loop-back advice when accuracy misses the target.

## Labs Included

1. **Lab 3.1 — Problem Definition:** [`labs/lab_3_1_problem_definition.ipynb`](labs/lab_3_1_problem_definition.ipynb) — Validate and render classification, detection, and template canvases.
2. **Lab 3.2 — Data Strategy:** [`labs/lab_3_2_data_strategy.ipynb`](labs/lab_3_2_data_strategy.ipynb) — Inter-annotator agreement, four split strategies, leakage detection, and data checklist.
3. **Lab 3.3 — End-to-End Lifecycle:** [`labs/lab_3_3_lifecycle.ipynb`](labs/lab_3_3_lifecycle.ipynb) — Complete seven-stage run, manifest verification, and loop-back demonstration.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

To run unit tests, notebook validation, and lint checks from `module_03_dl_workflow/`:

```bash
make test
make lint
```

All labs run offline on CPU using local sample CSVs and synthetic images (see [`docs/DATA.md`](docs/DATA.md)).
