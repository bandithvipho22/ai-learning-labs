# Module 7 — Deep Learning Model Evaluation

Measure a classifier honestly, read its confusion matrix, study the mistakes it
makes, and compare two models with uncertainty. One command produces a complete
Markdown and HTML evaluation report from a `predictions.npz` file.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

---

## 1. Overview

A trained model is a claim: "this works". Evaluation tests that claim with the
same test set, the right metric, an interval and a careful look at the wrong
images. This module builds `evaltk`, a toolkit that turns predictions into
metrics, confusion matrices, calibration checks, error tags, model comparisons
and a report a reviewer can read.

---

## 2. What you will learn

- **Lesson 7.1 — Evaluation metrics.** Compute accuracy, precision, recall and
  F1 with macro, weighted and micro averages; see accuracy mislead on imbalanced
  data; read ROC and precision-recall curves; sweep a threshold; check
  calibration with a reliability diagram and ECE; beat a majority baseline.
- **Lesson 7.2 — Confusion matrix.** Fill the TP, FP, FN and TN cells by hand
  and verify precision 0.80, recall 0.667, F1 0.727 and accuracy 0.85 in code;
  draw raw and row-normalised matrices; read a per-class report; list the most
  confused pairs in a five-class problem.
- **Lesson 7.3 — Error analysis and comparison.** Review the most confident
  mistakes, tag them, summarise the patterns, put bootstrap intervals around
  accuracy and macro F1, run a paired bootstrap and McNemar test, compare cost,
  and write the six-section evaluation report.

---

## 3. Prerequisites and hardware

- Python 3.10 or newer; tested on 3.13.
- NumPy, pandas, matplotlib, scikit-learn, SciPy, Pillow, PyTorch, torchvision
  and PyYAML.
- Install the shared helpers first: `uv sync --all-packages./shared`.
- Evaluation runs on a CPU in seconds. The optional baseline trainer runs on an
  8 GB GPU or on CPU; the 8 GB contract uses mixed precision, image size 160,
  batch 32 and automatic batch back-off. On a larger card, add
  `--simulate-8gb` to `uv run python -m evaltk.train_baseline`.
- Full training needs the mini pets dataset and an internet connection once.

---

## 4. Quick start

From the repository root:

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs/labs/module_07_evaluation
uv sync --all-packages
uv run python -m evaltk.cli smoke
```

Open `outputs/smoke/reports/evaluation_report.html`. The smoke run uses
synthetic predictions, needs no dataset and finishes in seconds.

**Windows PowerShell without `make`**

```powershell
uv sync --all-packages
uv run python -m evaltk.cli smoke
uv run python -m pytest tests -q
uv run python -m ruff check .
uv run python -m ruff format --check .
```

**With a model from Module 6 or the included baseline**

```bash
uv run python -m evaltk.train_baseline --prepare --out outputs/resnet18
uv run python -m evaltk.cli report --pred outputs/resnet18/predictions.npz --classes cat dog --out reports
```

`--prepare` downloads Oxford-IIIT Pet once. Skip it if `data/pets_mini` already
exists. The report refuses a second run on the same test set unless you pass
`--force`.

---

## 5. Project structure

```text
module_07_evaluation/
├── README.md                       # this file
├── pyproject.toml                  # installs the src package in editable mode
├── Makefile                        # setup, check-env, smoke, test, lint, run-all
├── configs/
│   ├── evaluation.yaml             # one model, report settings
│   └── comparison.yaml             # two models on the same test rows
├── data/.gitkeep                   # mini pets and predictions are not committed
├── docs/DATA.md                    # dataset licence, prediction format
├── outputs/.gitkeep                # reports, figures and run summaries
├── reports/figures/.gitkeep        # default report location for the CLI
├── src/evaltk/
│   ├── __init__.py                 # public exports
│   ├── predictions.py              # npz reader/writer and synthetic predictions
│   ├── metrics.py                  # accuracy, precision, recall, F1, ROC, thresholds
│   ├── calibration.py              # reliability bins, ECE, Brier score
│   ├── compare.py                  # bootstrap intervals, paired tests, McNemar
│   ├── errors.py                   # confident mistakes and tag sheets
│   ├── plots.py                    # every figure used in the report
│   ├── report.py                   # TestSetGuard and the Markdown/HTML report
│   ├── train_baseline.py           # SmallCNN / ResNet-18 baseline, --smoke path
│   └── cli.py                      # report and smoke verbs
├── labs/
│   ├── lab_7_1_metrics/
│   ├── lab_7_2_confusion_matrix/
│   └── lab_7_3_error_analysis_comparison/
└── tests/                          # fast CPU tests, synthetic predictions
```

---

## 6. Lab index

| Lab | Format | Handbook lesson | Command / Notebook | Time (GPU / CPU) | Peak memory |
|---|---|---|---|---|---|
| 7.1 Metrics | `Hybrid` | 7.1 | `uv run python labs/lab_7_1_metrics/metrics_lab.py` & `labs/lab_7_1_metrics/notebooks/classification_metrics_and_calibration.ipynb` | n/a / 5 s | under 0.5 GB RAM |
| 7.2 Confusion matrix | `Hybrid` | 7.2 | `uv run python labs/lab_7_2_confusion_matrix/confusion_lab.py` & `labs/lab_7_2_confusion_matrix/notebooks/confusion_matrix_analysis.ipynb` | n/a / 4 s | under 0.5 GB RAM |
| 7.3 Error analysis and comparison | `Hybrid` | 7.3 | `uv run python labs/lab_7_3_error_analysis_comparison/error_analysis.py --boot 1000` & `labs/lab_7_3_error_analysis_comparison/notebooks/error_analysis_and_model_comparison.ipynb` | n/a / 15 s | under 1 GB RAM |
| Full report from a model | `.py` | 7.1–7.3 | `uv run python -m evaltk.cli report --pred outputs/resnet18/predictions.npz --classes cat dog` | n/a / 10 s | under 1 GB RAM |
| Baseline training (optional) | `.py` | 6.6, 7.3 | `uv run python -m evaltk.train_baseline --prepare --out outputs/resnet18` | about 2 min / 8 min for 60 images per class | 6.5 GB GPU or CPU RAM |

Evaluation is CPU-only. The GPU column matters only for the optional baseline
training path.

---

## 7. Step-by-step instructions

### Step 1 — Smoke report

```bash
uv run python -m evaltk.cli smoke
```

Expect a synthetic three-class model and a weaker baseline, a full report, ten
figures and a guard file. Open `outputs/smoke/reports/evaluation_report.html`
and read the six numbered sections in order.

### Step 2 — Lab 7.1: metrics and thresholds

```bash
uv run python labs/lab_7_1_metrics/metrics_lab.py
```

Look at `outputs/lab_7_1/threshold_sweep.csv` and
`figures/roc_curve.png`. The imbalanced example prints accuracy 0.98 with fraud
recall 0.00: that is the lesson in one row.

### Step 3 — Lab 7.2: confusion matrix

```bash
uv run python labs/lab_7_2_confusion_matrix/confusion_lab.py
```

The script checks the hand-worked example in code, then draws
`two_by_two.png` and both binary matrices. The five-class section prints the
most confused pairs without you naming them.

### Step 4 — Lab 7.3: mistakes and comparison

```bash
uv run python labs/lab_7_3_error_analysis_comparison/error_analysis.py --boot 1000
```

Read the gallery, the tag chart and the cost table. Open
`outputs/lab_7_3/reports/evaluation_report.md` and its HTML twin. Edit
`outputs/lab_7_3/error_tags.csv` after a human review; `error_tagger.py`
validates the vocabulary and redraws the chart.

### Step 5 — Evaluate a real model

```bash
uv run python -m evaltk.train_baseline --prepare --out outputs/resnet18
uv run python -m evaltk.cli report --pred outputs/resnet18/predictions.npz --classes cat dog --out reports
```

Look for the accuracy interval, the weakest class, the top confused pair and the
calibration gap. To compare two models, put both prediction files in the config
or pass `--compare`.

---

## 8. Configuration

`configs/evaluation.yaml` keys that matter:

| Key | Meaning | Default |
|---|---|---|
| `predictions` | Prediction archive to evaluate | `outputs/resnet18/predictions.npz` |
| `classes` | Class order for the probability columns | `[cat, dog]` |
| `out` | Report folder | `reports` |
| `model_name` | Name shown in tables and the title | metadata or file stem |
| `n_boot` | Bootstrap resamples for intervals | `2000` |
| `seed` | Bootstrap seed | `42` |
| `calibration_bins` | Confidence buckets in the reliability diagram | `10` |
| `gallery_size` | Confident mistakes shown in the gallery | `12` |
| `goal` | One sentence used in section 1 | generated default |
| `comparison.predictions` | Optional second archive on the same rows | not set |
| `comparison.name` | Name of the second model | file stem |

Config classes are ignored with a warning when they do not match the prediction
file; explicit `--classes` is always an error when it mismatches. The
`test_set_guard.json` file in the output folder records each evaluation and is
checked before a second report is allowed.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `This test set was already evaluated` | The guard refuses a second use | Read the first report; use `--force` only to repeat the final evaluation intentionally |
| `prediction file not found` | The baseline was not trained or the path is wrong | Run `uv run python -m evaltk.train_baseline --prepare --out outputs/resnet18`, or use `uv run python -m evaltk.cli smoke` |
| `classes do not match` | `--classes` order or names differ from the archive | Check `predictions.npz` classes; use `--classes` in the file order |
| Download fails | No network or blocked proxy | Stay with synthetic predictions; complete the analysis labs offline |
| Training runs out of memory | Image size or batch too large | Lower `--image-size` to 128, `--batch-size` to 16; the script also backs off automatically |
| DataLoader freezes on Windows | Spawned workers re-import the script | The module forces `num_workers=0`; keep the `if __name__ == "__main__":` guard |
| Figures missing in HTML | The HTML moved away from `figures/` | Keep the report and its `figures/` folder together |
| Slow bootstrap | Many resamples and many classes | Use `--n-boot 500` for exploration and 2000 or more for the final report |

More environment help is in
[the repository troubleshooting guide](../../docs/troubleshooting.md).

---

## 10. Exercises

1. **Easy — read a report.** Open the smoke HTML report and write one sentence
   for each section. Name the weakest class and the most confused pair.
2. **Medium — move a threshold.** In Lab 7.1, pick the threshold that keeps
   precision above 0.85. Report the recall you paid for it, and say which
   business case would accept that trade.
3. **Medium — tag with a human.** Tag ten mistakes in `error_tags.csv`, rerun
   `error_tagger.py`, and compare the chart with the automatic suggestions.
   Which suggestions were wrong, and why?
4. **Harder — compare two real models.** Train SmallCNN and ResNet-18 on the
   same split, evaluate both with `evaltk`, and report accuracy, macro F1,
   intervals, McNemar p-value, latency and size. Decide which one you would
   ship and on what grounds.
5. **Harder — extend the report.** Add a per-class calibration table to
   `report.py` and one figure. Add a test that proves a deliberately
   overconfident class produces a larger gap than a calibrated one.

---

## 11. Key ideas recap

- Choose the metric from the cost of each mistake; accuracy alone hides rare
  failures.
- The confusion matrix shows who was mistaken for whom; precision and recall
  read it from two sides.
- Confidence is not correctness until calibration says so; the reliability
  diagram and ECE measure the gap.
- Compare models on the same test rows with an interval and a paired test; a
  difference smaller than the interval is not a winner.
- Error analysis is the cheapest improvement loop: read the confident mistakes,
  group them, fix data or labels, then re-evaluate.

Next: [Module 8 — Responsible AI Practices](../../docs/handbook-map.md#module-8--responsible-ai-practices-3-h),
where the same evidence is used to check leakage, imbalance and model limits.

---

## Interactive Notebooks & Execution Formats

| Lab | Format | Notebook / Entry Point | Rationale |
|---|---|---|---|
| 7.1 Metrics & calibration | **Hybrid** | [`labs/lab_7_1_metrics/notebooks/classification_metrics_and_calibration.ipynb`](labs/lab_7_1_metrics/notebooks/classification_metrics_and_calibration.ipynb) + `metrics_lab.py` | Interactive threshold cost sweeps, ROC/PR & ECE reliability plots |
| 7.2 Confusion matrix | **Hybrid** | [`labs/lab_7_2_confusion_matrix/notebooks/confusion_matrix_analysis.ipynb`](labs/lab_7_2_confusion_matrix/notebooks/confusion_matrix_analysis.ipynb) + `confusion_lab.py` | Raw vs row-normalised heatmaps & confused class pairs |
| 7.3 Error analysis & tagger | `error_analysis`: **Hybrid** · `error_tagger`: Script | [`labs/lab_7_3_error_analysis_comparison/notebooks/error_analysis_and_model_comparison.ipynb`](labs/lab_7_3_error_analysis_comparison/notebooks/error_analysis_and_model_comparison.ipynb) + `error_analysis.py`, `error_tagger.py` | Bootstrap CIs, McNemar's test & confident mistakes + CLI CSV tagger |

## 12. License and credits

Code is released under the [MIT License](../../docs/LICENSE). Oxford-IIIT Pet keeps
its CC BY-SA 4.0 licence; see [docs/DATA.md](docs/DATA.md). The report structure
follows the *AI Models with Python Lessons Handbook* Module 7 (5 hours). The
baseline trainer uses torchvision's ResNet-18 and the shared `labkit` helpers.
