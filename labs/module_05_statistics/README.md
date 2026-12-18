# Module 5 — Statistical Foundations

Describe an image dataset, understand randomness, and judge whether a result is
real. One command turns a folder of images into an exploratory report with
figures, confidence intervals and plain-English findings.

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-2e75b6)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

---

## 1. Overview

Describe an image dataset before you model it. This module turns a folder of
images into a feature table, a set of figures and a generated EDA report, then
adds the probability and inference tools needed to say whether a difference is
real.

## 2. What you will learn

- **Lesson 5.1 — Descriptive statistics and EDA.** Compute mean, median,
  standard deviation, IQR and skewness; choose the right plot; extract seven
  features from every image and write a rule-based EDA report with three
  observations and one action per observation.
- **Lesson 5.2 — Probability and distributions.** Simulate normal, exponential
  and binomial data with a seeded generator; apply the 68-95-99.7 rule; use
  z-scores to flag outliers; watch the Central Limit Theorem narrow the spread
  of sample means; see softmax outputs sum to 1; separate standard deviation
  from standard error.
- **Lesson 5.3 — Inferential statistics.** Run Welch's t-test and the
  Mann-Whitney U test, measure effect size with Cohen's d, read Pearson and
  Spearman correlations, put a bootstrap confidence interval around accuracy,
  compare two models on the same test images, and see a multiple-testing false
  positive.

---

## 3. Prerequisites and hardware

- Python 3.10 or newer. The repository is tested on 3.13.
- NumPy, pandas, matplotlib, SciPy, Pillow and PyYAML.
- No GPU is needed. The module is **CPU-only by design** and peaks well below
  1 GB of RAM on the smoke data.
- The shared `labkit` package must be installed: `uv sync --all-packages./shared`.
- For the full dataset, about 1 GB of disk and an internet connection once.

---

## 4. Quick start

From the repository root:

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs/labs/module_05_statistics
uv sync --all-packages
uv run python -m imgstats.cli smoke
```

The smoke command writes a complete report from 27 synthetic images in a few
seconds. Open `outputs/smoke/eda_report.md`.

**Windows PowerShell without `make`**

```powershell
uv sync --all-packages
uv run python -m imgstats.cli smoke
uv run python -m pytest tests -q
uv run python -m ruff check .
uv run python -m ruff format --check .
```

**Full dataset**

```bash
uv run python -m imgstats.cli data --per-class 60
uv run python -m imgstats.cli report --data data/pets_mini --out reports
```

The download is roughly 800 MB and happens once. If you are offline, stay with
`--smoke` and the synthetic samples in the labs; every idea in the module is
still visible.

---

## 5. Project structure

```text
module_05_statistics/
├── README.md                  # this file
├── pyproject.toml             # installs the src package in editable mode
├── Makefile                   # setup, test, lint, smoke, run-all, clean
├── configs/
│   ├── eda.yaml               # dataset, output, seed and rule thresholds
│   └── simulations.yaml       # Lesson 5.2 simulation settings
├── data/
│   ├── .gitkeep               # downloaded data is ignored by git
│   └── sample_predictions.csv # 240 synthetic predictions for Lesson 5.3
├── docs/DATA.md               # dataset source, licence and citation
├── outputs/.gitkeep           # generated reports and figures
├── reports/figures/.gitkeep   # default report location for the CLI
├── src/imgstats/
│   ├── __init__.py            # public exports
│   ├── features.py            # seven per-image features and mean images
│   ├── describe.py            # summaries, balance, z-scores and rules
│   ├── distributions.py       # seeded simulations, CLT, softmax, standard error
│   ├── inference.py           # tests, correlation, bootstrap, comparison
│   ├── report.py              # figures plus the generated Markdown report
│   └── cli.py                 # report, smoke, features and data verbs
├── labs/
│   ├── lab_5_1_descriptive_eda/
│   ├── lab_5_2_probability_distributions/
│   └── lab_5_3_inferential_statistics/
└── tests/                     # fast CPU tests, synthetic data only
```

---

## 6. Lab index

| Lab | Format | Handbook lesson | Command / Notebook | Time (GPU / CPU) | Peak memory |
|---|---|---|---|---|---|
| 5.1 Descriptive EDA | `Hybrid` | 5.1 | `uv run python labs/lab_5_1_descriptive_eda/eda.py --smoke` & `labs/lab_5_1_descriptive_eda/notebooks/descriptive_eda.ipynb` | n/a / 20 s | under 0.5 GB RAM |
| 5.2 Probability and distributions | `Hybrid` | 5.2 | `uv run python labs/lab_5_2_probability_distributions/distributions_lab.py` & `labs/lab_5_2_probability_distributions/notebooks/distributions_and_clt.ipynb` | n/a / 5 s | under 0.3 GB RAM |
| 5.3 Inference and comparison | `Hybrid` | 5.3 | `uv run python labs/lab_5_3_inferential_statistics/inference_lab.py` & `labs/lab_5_3_inferential_statistics/notebooks/hypothesis_testing_and_bootstrap.ipynb` | n/a / 10 s | under 0.5 GB RAM |
| Full EDA report | `.py` | 5.1–5.3 | `uv run python -m imgstats.cli report --data data/pets_mini --out reports` | n/a / 20 s for 120 images | under 1 GB RAM |

There is no GPU path in this module. The "GPU" column is marked n/a on purpose.

---

## 7. Step-by-step instructions

### Step 1 — Smoke report

```bash
uv run python -m imgstats.cli smoke
```

Look at `outputs/smoke/eda_report.md` and the five PNG files in
`outputs/smoke/figures/`. Expect class balance, brightness and sharpness
tables, a mean image per class, and a top-three findings section. The console
prints every path.

### Step 2 — Lab 5.1: describe your dataset

```bash
uv run python labs/lab_5_1_descriptive_eda/eda.py --data data/pets_mini
```

Expect `outputs/lab_5_1/features.csv` with one row per image and
`outputs/lab_5_1/eda_report.md`. Open
`figures/brightness_sharpness_hist.png` first: overlapping histograms are
normal; a completely separated pair is a warning that brightness alone could
solve the task.

### Step 3 — Lab 5.2: probability shapes

```bash
uv run python labs/lab_5_2_probability_distributions/distributions_lab.py
```

The console prints measured percentages within one, two and three standard
deviations. Open `outputs/lab_5_2/normal_rule.png` and
`outputs/lab_5_2/clt_panel.png`. The CLT panel should show four bell shapes that
get narrower as `n` grows.

### Step 4 — Lab 5.3: is the difference real?

```bash
uv run python labs/lab_5_3_inferential_statistics/inference_lab.py
```

Read the test table and the bootstrap line. Open
`outputs/lab_5_3/correlation_heatmaps.png`. The summary is written to
`outputs/lab_5_3/lab_5_3_summary.md`. The multiple-testing demo reports one
false positive in twenty null tests, which is the expected rate at
`alpha=0.05`.

### Step 5 — Full report with your own thresholds

Edit `configs/eda.yaml`, then:

```bash
uv run python -m imgstats.cli report --config configs/eda.yaml
```

The default output is `reports/eda_report.md`. Every number in the report is
regenerated; nothing is typed by hand.

---

## 8. Configuration

`configs/eda.yaml` keys that matter:

| Key | Meaning | Default |
|---|---|---|
| `data` | ImageFolder root, relative to the module | `data/pets_mini` |
| `out` | Report folder | `reports` |
| `seed` | Sampling seed for the feature table | `42` |
| `limit` | Optional maximum number of images | empty (all) |
| `thresholds.imbalance_ratio` | Flag a class ratio above this | `3.0` |
| `thresholds.brightness_shift_std` | Flag a class brightness spread above this many pooled standard deviations | `1.0` |
| `thresholds.sharpness` | Median sharpness below this is reviewed | `50.0` |
| `thresholds.min_side` | Short side below this is reviewed | `64.0` |
| `thresholds.dark` / `bright` | Brightness outside this range is extreme | `40` / `215` |
| `thresholds.outlier_z` | Absolute z-score used for outlier flags | `3.0` |

`configs/simulations.yaml` holds the normal, exponential, binomial, CLT and
standard-error settings for Lesson 5.2. Every simulation is seeded.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `dataset folder not found` | Mini pets was never prepared | Run `uv run python -m imgstats.cli data --per-class 60`, or use `--smoke` |
| Download fails | No network or blocked proxy | Use synthetic data; the labs are complete without the real photos |
| Report has zero rows | The folder is not in `split/class/image` or `class/image` layout | Check the tree with `Get-ChildItem -Recurse data` |
| Figures do not open | The report moved without its `figures/` folder | Keep `eda_report.md` and `figures/` together |
| Slow extraction | Very large images | Pass `--limit 100` or resize a copy of the dataset |
| `ModuleNotFoundError: imgstats` | `src` is not on the path | Use `uv sync --all-packages` or run from the module with `PYTHONPATH=src` |
| Windows path errors | Mixed separators in a config file | Use forward slashes in YAML |

More environment help is in
[the repository troubleshooting guide](../../docs/troubleshooting.md).

---

## 10. Exercises

1. **Easy — read the report.** Open the smoke report and name the three
   findings. For each, say which figure supports it. Hint: brightness shift is
   visible in the first histogram and in the box plot.
2. **Medium — change a threshold.** Set `imbalance_ratio` to `2.0` in
   `configs/eda.yaml`, rerun, and explain why a warning appears or disappears.
   Hint: 6 versus 2 images is exactly 3.0 to 1, so the strict comparison matters.
3. **Medium — measure coverage.** In `tests/test_inference.py`, change the
   bootstrap coverage simulation to 200 repetitions. Report the coverage and
   explain why it is close to, but not exactly, 95 percent.
4. **Harder — add a rule.** Add a red-channel shift rule to
   `rule_based_findings`, with an observation, evidence and action. Add one test
   that proves it fires on a constructed table. Hint: reuse the brightness-shift
   structure.
5. **Harder — compare your own models.** Replace `data/sample_predictions.csv`
   with predictions from Module 6 (same `y_true` and `y_pred` columns) and run
   Lab 5.3. Report the accuracy interval and whether the two models differ by
   more than the interval.

---

## 11. Key ideas recap

- Centre, spread and shape: always describe all three before trusting a mean.
- EDA finds missing classes, odd sizes, dark cameras and blurry images before a
  model wastes time learning them.
- Randomness has a shape; the normal curve and the 68-95-99.7 rule convert
  z-scores into intuition.
- Averages become more reliable as samples grow (CLT), so a 100-image test set
  carries a wide interval.
- A p-value is not the probability that the null hypothesis is true; report the
  effect size and a confidence interval as well.

Next: [Module 6 — Developing Deep Learning Models](../../docs/handbook-map.md#module-6--developing-deep-learning-models-using-python-17-h),
where these features and intervals become model dashboards and experiment logs.

---

## Interactive Notebooks & Execution Formats

All three statistics labs use a **Hybrid (`Notebook + CLI`)** format importing `imgstats`:

| Lab | Format | Notebook | CLI Script |
|---|---|---|---|
| 5.1 Descriptive EDA | **Hybrid** | [`labs/lab_5_1_descriptive_eda/notebooks/descriptive_eda.ipynb`](labs/lab_5_1_descriptive_eda/notebooks/descriptive_eda.ipynb) | `labs/lab_5_1_descriptive_eda/eda.py` |
| 5.2 Distributions & CLT | **Hybrid** | [`labs/lab_5_2_probability_distributions/notebooks/distributions_and_clt.ipynb`](labs/lab_5_2_probability_distributions/notebooks/distributions_and_clt.ipynb) | `labs/lab_5_2_probability_distributions/distributions_lab.py` |
| 5.3 Inferential statistics | **Hybrid** | [`labs/lab_5_3_inferential_statistics/notebooks/hypothesis_testing_and_bootstrap.ipynb`](labs/lab_5_3_inferential_statistics/notebooks/hypothesis_testing_and_bootstrap.ipynb) | `labs/lab_5_3_inferential_statistics/inference_lab.py` |

Launch JupyterLab from `labs/` (`uv run jupyter lab`) with the **`Python 3 (ai-models-labs)`** kernel.

## 12. License and credits

Code is released under the [MIT License](../../docs/LICENSE). The Oxford-IIIT Pet
dataset keeps its own CC BY-SA 4.0 licence; see [docs/DATA.md](docs/DATA.md) for
the source and citation. The module follows the *AI Models with Python Lessons
Handbook* (Module 5, 6 hours), and the synthetic generators come from the shared
`labkit` package.
