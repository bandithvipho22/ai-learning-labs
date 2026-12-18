# Module 3 — Deep Learning Development Workflow

[![Python](https://img.shields.io/badge/python-3.10%2B-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

Turn a business question into a validated problem canvas, a measured labelling
process, a leakage-free split plan, and a seven-stage pipeline whose every
artefact is hashed and reproducible.

---

## 1. What this module is

Two hours of planning that save two weeks of model tuning. You will write the
finish line before writing model code, check that two annotators agree, choose a
split strategy and defend it, and run a tiny end-to-end lifecycle that stops and
tells you what to fix when accuracy misses the target.

The package is called `blueprint`. Everything runs on a CPU in seconds.

## 2. What you will learn

| Handbook lesson | You will be able to |
|---|---|
| 3.1 Problem definition and project objectives | Fill the five-box canvas, choose classification / detection / segmentation, and write a SMART objective. |
| 3.2 Data collection, labeling and preparation | Write a labelling guideline, compute percent agreement and Cohen's kappa, and plan random, stratified, group-aware or time-based splits with a leakage check. |
| 3.3 End-to-end lifecycle | Name the artefact of each of the seven stages, run the pipeline, and explain when to loop back to data or to the problem definition. |

Vocabulary from the handbook: decision, task type, measurable target,
constraint, annotation, agreement, leakage, artefact, lifecycle, loop back.

## 3. Prerequisites and hardware

- Python 3.10 or newer (tested on 3.13).
- The shared `labkit` package installed from `labs/shared/`.
- **Runs on an 8 GB GPU or CPU.** This module is CPU-only by design: the tiny
  model is 5,000 parameters and finishes in seconds. No GPU memory is used.
- No network connection is needed for any command in this README.

## 4. Quick start

```bash
# 1. from the repository root

# 2. install shared helpers once
uv sync --all-packages

# 3. enter the module and install it
cd labs/module_03_dl_workflow
uv sync --all-packages

# 4. smoke: seven stages on synthetic images, under 3 minutes
uv run python -m blueprint.cli smoke

# 5. first lab: validate and draw the canvases
uv run python labs/lab_3_1_problem_definition/render_canvas.py
```

Windows PowerShell, without `make`:

```powershell
uv sync --all-packages
uv run python -m pytest tests -q
uv run python -m ruff check .
uv run python -m ruff format --check .
uv run python -m blueprint.cli smoke
```

`make` equivalents:

| Target | Command |
|---|---|
| `make setup` | install requirements and the module in editable mode |
| `make check-env` | print Python, torch and device information |
| `make smoke` | `uv run python -m blueprint.cli smoke` |
| `make test` | `uv run python -m pytest tests -q` |
| `make lint` | ruff check plus format check |
| `make run-all` | all four lab scripts in order |
| `make clean` | remove `outputs/` and caches |

## 5. Project structure

```text
module_03_dl_workflow/
├── README.md                    # this file
├── Makefile                     # setup, test, lint, smoke, run-all
├── pyproject.toml               # makes `uv run python -m blueprint.cli` work
├── configs/
│   ├── canvas_invoice.yaml      # filled classification example
│   ├── canvas_container.yaml    # filled detection example
│   ├── canvas_template.yaml     # empty canvas: fails on purpose
│   ├── canvas_smoke.yaml        # tiny classification canvas for the smoke run
│   ├── canvas_stop_demo.yaml    # hard target for the loop-back demo
│   ├── data_checklist.yaml      # valid data-strategy checklist
│   ├── pipeline_smoke.yaml      # fast seven-stage config
│   ├── pipeline_invoice.yaml    # invoice canvas, synthetic stand-in model
│   └── pipeline_stop_demo.yaml  # untrained model, target missed
├── docs/DATA.md                 # synthetic data statement
├── data/.gitkeep                # downloads would go here (none needed)
├── outputs/.gitkeep             # generated runs and figures
├── src/blueprint/
│   ├── canvas.py                # validate, markdown, PNG, SMART checklist
│   ├── agreement.py             # percent agreement, kappa, confusion plot
│   ├── splits.py                # four strategies, leakage, checklist
│   ├── pipeline.py              # seven stages, loop-back recommendation
│   ├── manifest.py              # SHA-256 artefact manifest
│   └── cli.py                   # canvas | agreement | split | checklist | pipeline | smoke
├── labs/
│   ├── lab_3_1_problem_definition/   # canvas renderer
│   ├── lab_3_2_data_strategy/        # guideline, agreement, split planner, sample data
│   └── lab_3_3_lifecycle/            # success run and loop-back run
└── tests/                       # canvas, agreement, splits, manifest, pipeline
```

## 6. Lab index

| Lab | Format | Handbook lesson | Command / Notebook | Time CPU | Time GPU | Peak memory |
|---|---|---|---|---|---|---|
| 3.1 Problem definition | `.py` | 3.1 | `uv run python labs/lab_3_1_problem_definition/render_canvas.py` | < 10 s | same (CPU) | < 200 MB RAM |
| 3.2 Data strategy | `Hybrid` | 3.2 | `uv run python labs/lab_3_2_data_strategy/agreement_report.py` & `labs/lab_3_2_data_strategy/notebooks/data_strategy_and_splits.ipynb` | < 10 s | same | < 200 MB |
| 3.2 Split planner | `Hybrid` | 3.2 | `uv run python labs/lab_3_2_data_strategy/split_plan.py` & `labs/lab_3_2_data_strategy/notebooks/data_strategy_and_splits.ipynb` | < 10 s | same | < 200 MB |
| 3.3 Lifecycle | `.py` | 3.3 | `uv run python labs/lab_3_3_lifecycle/run_pipeline.py` | < 90 s | same | < 500 MB |
| CLI smoke | `.py` | all | `uv run python -m blueprint.cli smoke` | < 3 min | same | < 500 MB |

Timings are measured on a laptop CPU with Python 3.13. The pipeline never asks
for a GPU, so the 8 GB contract is trivially met: peak CUDA memory is 0 GB.

## 7. Step-by-step instructions

### Lab 3.1 — Fill the problem canvas

```bash
uv run python labs/lab_3_1_problem_definition/render_canvas.py
```

Look at `outputs/lab_3_1/canvas_invoice.png`: five boxes on one page. Read the
markdown version for the SMART table. The invoice canvas passes with no
problems; the container canvas shows how detection changes the output and
annotation. The template fails and lists what to fill in — that list is the
lesson.

The validator rejects a vague metric, a missing class list, an unknown task
type, and a canvas with fewer than two constraints. It warns about a missing
owner, timeline, stakeholder list or data estimate.

### Lab 3.2 — Measure agreement, then plan the split

```bash
uv run python labs/lab_3_2_data_strategy/agreement_report.py
uv run python labs/lab_3_2_data_strategy/split_plan.py
```

`outputs/lab_3_2/agreement_confusion.png` shows where two annotators disagree.
With 40 pages and four classes, raw agreement is 82.5% but kappa is 0.77: some
agreement is chance. The interpretation table tells you the action: substantial
agreement, start the pilot but review disagreements.

The split planner prints a reason for each strategy and writes CSVs for all
four. Under random and stratified strategies the same camera crosses splits;
the printed note makes the risk visible. Only the group-aware plan keeps a
camera together.

### Lab 3.3 — Run the lifecycle and loop back

```bash
uv run python labs/lab_3_3_lifecycle/run_pipeline.py
```

Two run folders appear under `outputs/lab_3_3/`. In each, read
`lifecycle.md`, then `artifacts.json`. Run 1 completes all seven stages. Run 2
stops after evaluation because the untrained model misses 0.95; the three later
stages are `skipped`, and a dashed arrow points back to collect.

To run the CLI on the invoice config:

```bash
uv run python -m blueprint.cli pipeline --config configs/pipeline_invoice.yaml
```

To see the loop-back with the CLI:

```bash
uv run python -m blueprint.cli pipeline --config configs/pipeline_stop_demo.yaml
```

### The seven stages and their artefacts

| Stage | Key question | Artefact in the run folder |
|---|---|---|
| define | What decision and metric? | `problem_canvas.md`, `inputs/canvas.json` |
| collect | Do we have enough correct data? | `raw/`, `labels.csv` |
| prepare | Is it split without leakage? | `dataset/`, `splits.csv`, `dataset_summary.json` |
| build | Which model learns the pattern? | `model.pt`, `training_log.json` |
| evaluate | Is it good enough, and where does it fail? | `metrics.json`, `run_summary.json` |
| deploy-stub | Can others use it reliably? | `deploy_stub.md`, `deploy_stub.json` |
| monitor-stub | Is it still working? | `monitor_stub.md`, `monitoring_plan.json` |

## 8. Configuration

Pipeline YAML keys (see `configs/pipeline_smoke.yaml`):

| Key | Meaning | Default |
|---|---|---|
| `canvas` | Path to the problem canvas YAML | `configs/canvas_smoke.yaml` |
| `classes` | Class folder names for the synthetic task | `[cat, dog]` |
| `per_class` | Images per class (total, split later) | 20 |
| `image_size` | Square image side in pixels | 32 |
| `epochs` | Training epochs | 2 |
| `batch_size` | Images per forward pass | 16 |
| `learning_rate` | Adam learning rate | 0.01 |
| `seed` | Split and training seed | 42 |
| `strategy` | `random`, `stratified`, `group` or `time` | `stratified` |
| `split` | Train / val / test fractions | 0.70 / 0.15 / 0.15 |
| `target_accuracy` | Optional override of the canvas target | canvas value |

Canvas keys are documented in `configs/canvas_template.yaml`. A canvas needs
`project`, `decision`, `task_type`, `output`, `metric.name`, a numeric
`metric.target` above 0 and at most 1, and at least two `constraints`.

Checklist keys: `rights`, `representative`, `enough`, `traceable`, `split`. Every
rights answer must be `true`, `enough.pilot_per_class` must be at least 100, and
the split fractions must sum to 1.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'blueprint'` | Run `uv sync --all-packages` from this folder. |
| `ModuleNotFoundError: labkit` | Run `uv sync --all-packages./shared` from this folder. |
| Canvas fails with "metric needs a target" | Use a number such as `0.92`, not a percent string. |
| Kappa is `nan` | Both annotators used one label everywhere; the implementation returns 1.0 for that case. Check for empty labels. |
| Split has an empty test set | The dataset is smaller than the split count. Use at least 3 images per class or a smaller number of splits. |
| `quality` command not found | That verb belongs to Module 4 (`imgprep`), not this module. |
| Pipeline stops after evaluate | Expected when validation accuracy is below target. Read the recommendation and fix data first. |
| `make: command not found` on Windows | Use the PowerShell commands in section 4. |

More: [`../../docs/troubleshooting.md`](../../docs/troubleshooting.md),
[`../../docs/gpu-8gb-guide.md`](../../docs/gpu-8gb-guide.md).

## 10. Exercises

1. **Easy — peer review.** Swap canvases with a partner. Find one missing
   constraint in theirs. The validator checks structure; a human checks meaning.
2. **Medium — chance correction.** Compute percent agreement and kappa by hand
   for the 2x2 matrix `[[40, 10], [20, 130]]`. Then run your numbers through
   `blueprint.agreement.cohen_kappa` to confirm.
3. **Medium — defend a split.** Add a `customer` column to the lab metadata and
   run the group strategy on it. Which split loses rows, and why is that honest?
4. **Hard — version an artefact.** Change one byte in a finished run's
   `lifecycle.md` and run `verify_manifest`. Explain why the run is no longer
   reproducible from its manifest.
5. **Hard — design the loop.** Extend the recommendation table with a fourth
   band for "test accuracy much lower than validation accuracy". What should the
   team check first?

Hints: exercise 2 uses `observed = 180/200`, expected from the row and column
shares; exercise 4 should show the file under `changed`; exercise 5 is about
distribution shift between validation and test.

## 11. Key ideas recap

- **Define the finish line first.** A canvas with a measurable target and named
  constraints prevents months of "is it good enough?".
- **Data is the product.** Agreement, traceability and a planned split decide
  more of the final score than model choice.
- **Split before you look.** Decide the strategy and check leakage before
  training; the test set is opened once.
- **Every stage leaves an artefact.** If a stage has no file, it did not happen;
  hash the files so the run can be reproduced.
- **The lifecycle is a loop.** Low accuracy sends you to labels and data first,
  not to a bigger model.

Next: [Module 4 — Image Data Preparation](../module_04_image_data/) turns these
plans into an actual clean, split, transformed image dataset.

## Interactive Notebooks & Execution Formats

| Lab | Format | Notebook / Entry Point | Rationale |
|---|---|---|---|
| 3.1 Problem canvas | Python Script | `labs/lab_3_1_problem_definition/render_canvas.py` | Batch YAML schema validation & canvas rendering |
| 3.2 Data strategy & splits | **Hybrid** | [`labs/lab_3_2_data_strategy/notebooks/data_strategy_and_splits.ipynb`](labs/lab_3_2_data_strategy/notebooks/data_strategy_and_splits.ipynb) + `agreement_report.py`, `split_plan.py` | Interactive Cohen's $\kappa$ confusion matrix and split-leakage comparison |
| 3.3 Lifecycle pipeline | Python Script | `labs/lab_3_3_lifecycle/run_pipeline.py` | Multi-stage orchestration & loop-back simulation |

Launch JupyterLab from `labs/` (`uv run jupyter lab`) with the **`Python 3 (ai-models-labs)`** kernel, or execute headlessly via `uv run python ../scripts/run_notebooks.py --module module_03_dl_workflow`.

## 12. License and credits

Code is released under the MIT License (see [`../../docs/LICENSE`](../../docs/LICENSE)).
The course structure follows the *AI Models with Python Lessons Handbook*
(trainer and learner edition, 2026), Module 3. Synthetic images come from
`labkit` and carry the repository licence. Dataset notes are in
[`docs/DATA.md`](docs/DATA.md).
