# Module 5 — Statistical Foundations

Describe an image dataset, explore probability distributions and the Central
Limit Theorem, and run rigorous hypothesis tests and bootstrap comparisons
(`imgstats` package + three interactive notebooks).

## Learning Objectives

- Compute robust descriptive statistics (mean/std vs median/IQR/skew), audit split and class balance, and detect z-score outliers in image EDA.
- Simulate normal, exponential, and binomial distributions, verify the 68–95–99.7% rule, inspect softmax probabilities, and demonstrate the Central Limit Theorem and standard error ($\text{SE} = s/\sqrt{n}$).
- Apply Welch's $t$-test, Mann-Whitney $U$, Cohen's $d$, Pearson/Spearman correlations, paired bootstrap confidence intervals, and Bonferroni multiple-testing correction.

## Labs Included

1. **Lab 5.1 — Descriptive EDA:** [`labs/lab_5_1_descriptive_eda.ipynb`](labs/lab_5_1_descriptive_eda.ipynb) — Per-image feature extraction, summary tables, EDA figures, z-score outliers, and rule-based findings.
2. **Lab 5.2 — Probability & Distributions:** [`labs/lab_5_2_probability_distributions.ipynb`](labs/lab_5_2_probability_distributions.ipynb) — Softmax, 68–95–99.7% rule, z-score outliers, CLT histograms, and SD vs SE scaling.
3. **Lab 5.3 — Inferential Statistics:** [`labs/lab_5_3_inferential_statistics.ipynb`](labs/lab_5_3_inferential_statistics.ipynb) — Welch $t$ / Mann-Whitney $U$ / Cohen's $d$, correlation heatmaps, bootstrap accuracy CIs, paired model comparison, and Bonferroni correction.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from `labs/` with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

To run unit tests, notebook validation, and lint checks from `module_05_statistics/`:

```bash
make test
make lint
```

All labs run offline on CPU using local sample CSVs and synthetic images (see [`docs/DATA.md`](docs/DATA.md)).
