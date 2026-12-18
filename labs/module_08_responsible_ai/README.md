# Module 8 - Responsible AI Practices

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

Detect overfitting and leakage, measure class imbalance and slice-level bias,
and document a model honestly with a model card, a review threshold and a
privacy check - on one 8 GB GPU or a plain CPU.

---

## 1. Overview

A high test score is not the same as a trustworthy model. This module practices
the checks that expose the difference: learning curves, leakage detection,
per-class and per-slice metrics, a written model card, a human review rule and a
privacy pass over image metadata.

## 2. What you will learn

- **Lesson 8.1 - Overfitting, underfitting and data leakage.** Read train and
  validation curves, apply five regularisation remedies, split before fitting
  any statistic, and detect duplicate, near-duplicate, shared-group and
  filename-label leakage.
- **Lesson 8.2 - Class imbalance and model bias.** Build a 95/5 dataset, compare
  weighted loss, a weighted sampler, post-split oversampling and minority
  augmentation, then measure per-class recall, macro-F1 and slice gaps.
- **Lesson 8.3 - Ethical considerations and responsible AI use.** Write a model
  card from YAML, simulate a human-review confidence threshold, strip EXIF/GPS
  from images, and work through the responsible-AI checklist and case study.

## 3. Prerequisites and hardware

- Python 3.10 or newer (tested on 3.13).
- PyTorch 2.3+ and torchvision 0.18+. CPU is enough for every lab.
- The shared `labkit` package, installed from `../shared`.
- Runs on an **8 GB GPU or CPU**. The tiny CNNs use well under 1 GB; there is no
  long training path in this module. Full lab runs finish in a few minutes on a
  CPU laptop. On a larger card, add `--simulate-8gb` to the regularisation and
  imbalance training scripts.

## 4. Quick start - five commands

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs/labs/module_08_responsible_ai
uv sync --all-packages
uv run python -m rai.cli smoke
```

PowerShell without `make`:

```powershell
uv sync --all-packages
uv run python -m rai.cli smoke
uv run python -m pytest tests -q
uv run python -m ruff check .
```

## 5. Project structure

```text
module_08_responsible_ai/
├── README.md                    # this file
├── pyproject.toml               # installs the `rai` package
├── Makefile                     # setup, smoke, test, lint, run-all
├── configs/                     # regularisation, imbalance, audit, card, checklist
├── docs/DATA.md                 # generated datasets and metadata schema
├── data/                        # generated images and meta.csv (git-ignored)
├── outputs/                     # runs, figures, reports (git-ignored)
├── src/rai/                     # importable package
│   ├── regularisation.py        # underfit/overfit curves, five CNN recipes
│   ├── leakage.py               # duplicate, group, name and A/B leakage checks
│   ├── imbalance.py             # weights, sampler, oversampling, experiment
│   ├── slices.py                # Wilson intervals, slice table and error bars
│   ├── model_card.py            # card renderer, review simulation, checklist
│   ├── privacy.py               # EXIF/GPS stripping and reports
│   └── cli.py                   # audit, card, leak-check, checklist, smoke
├── labs/
│   ├── lab_8_1_overfit_leakage/ # polynomial, ablation, leakage A/B, detectors
│   ├── lab_8_2_imbalance_bias/  # 95/5 experiment and slice analysis
│   └── lab_8_3_ethics_model_card/ # card, review threshold, EXIF, case study
└── tests/                       # 36 fast CPU tests, synthetic data only
```

## 6. Lab index

| Lab | Format | Handbook lesson | Command / Notebook | Time (CPU) | Peak memory |
|---|---|---|---|---|---|
| 8.1a | `Hybrid` | 8.1 curves | `uv run python labs/lab_8_1_overfit_leakage/overfit_demo.py` & `labs/lab_8_1_overfit_leakage/notebooks/overfitting_regularisation_and_leakage.ipynb` | < 5 s | < 200 MB |
| 8.1b | `Hybrid` | 8.1 remedies | `uv run python labs/lab_8_1_overfit_leakage/regularisation_ablation.py --smoke` & `labs/lab_8_1_overfit_leakage/notebooks/overfitting_regularisation_and_leakage.ipynb` | ~ 20 s | < 1 GB |
| 8.1c | `Hybrid` | 8.1 leakage A/B | `uv run python labs/lab_8_1_overfit_leakage/leakage_experiment.py` & `labs/lab_8_1_overfit_leakage/notebooks/overfitting_regularisation_and_leakage.ipynb` | < 5 s | < 300 MB |
| 8.1d | `.py` | 8.1 detectors | `uv run python labs/lab_8_1_overfit_leakage/leak_checks.py` | < 5 s | < 300 MB |
| 8.2a | `Hybrid` | 8.2 imbalance | `uv run python labs/lab_8_2_imbalance_bias/imbalance_experiment.py --smoke` & `labs/lab_8_2_imbalance_bias/notebooks/class_imbalance_and_slice_fairness.ipynb` | ~ 20 s | < 1 GB |
| 8.2b | `Hybrid` | 8.2 slices | `uv run python labs/lab_8_2_imbalance_bias/slice_analysis.py --meta data/smoke/meta.csv` & `labs/lab_8_2_imbalance_bias/notebooks/class_imbalance_and_slice_fairness.ipynb` | < 3 s | < 300 MB |
| 8.3a | `.py` | 8.3 model card | `uv run python labs/lab_8_3_ethics_model_card/make_model_card.py` | < 2 s | < 200 MB |
| 8.3b | `Hybrid` | 8.3 review | `uv run python labs/lab_8_3_ethics_model_card/human_in_the_loop.py` & `labs/lab_8_3_ethics_model_card/notebooks/human_in_the_loop_thresholds.ipynb` | < 3 s | < 300 MB |
| 8.3c | `.py` | 8.3 privacy | `uv run python labs/lab_8_3_ethics_model_card/strip_exif.py` | < 3 s | < 300 MB |
| Audit | `.py` | all | `uv run python -m rai.cli audit --run outputs/imbalance_demo --meta data/smoke/meta.csv --out reports` | < 3 s | < 400 MB |

Remove `--smoke` for the full ablation (40 images per class, 4 epochs) and the
full 400/20 imbalance experiment (3 epochs). Both still fit on a CPU.

## 7. Step-by-step instructions

### Lab 8.1a - see underfitting and overfitting

```bash
uv run python labs/lab_8_1_overfit_leakage/overfit_demo.py
```

The terminal prints train MSE, validation MSE and the gap for degrees 1, 3 and
11. Degree 1 has a high error on both sets (underfit). Degree 3 has a low
validation error (good fit). Degree 11 has the lowest train error and a much
higher validation error (overfit). Open
`outputs/lab_8_1/polynomial_curves.png`: the high-degree curve wiggles through
noise.

### Lab 8.1b - regularisation ablation

```bash
uv run python labs/lab_8_1_overfit_leakage/regularisation_ablation.py --smoke
```

Five recipes train on the same tiny synthetic dataset. Look at:

- `outputs/lab_8_1_regularisation/regularisation_gap.csv` - train accuracy,
  validation accuracy and the gap for each recipe.
- `outputs/lab_8_1_regularisation/regularisation_curves.png` - dotted lines are
  training loss, solid lines are validation loss.
- `outputs/lab_8_1_regularisation/run_summary.json` - device, seconds, image size.

On a tiny dataset the gap is noisy. The lesson is the method: compare recipes on
the validation split, never on the test split.

### Lab 8.1c - leakage inflates the score

```bash
uv run python labs/lab_8_1_overfit_leakage/leakage_experiment.py
```

The same nearest-neighbour classifier is trained twice. The leaky split has one
near-copy of every test image in train and fits normalisation on all images.
The clean split keeps whole groups on one side and fits normalisation on train
only. The terminal prints both accuracies and the inflation.
`outputs/lab_8_1/leakage_ab.png` shows the two bars. Expect the leaky score near
1.00 and the clean score near chance on this deliberately hard synthetic task.

### Lab 8.1d - run the leak detectors

```bash
uv run python labs/lab_8_1_overfit_leakage/leak_checks.py
```

On first run this creates `data/leaky_demo/` with planted exact duplicates
across train and test, near duplicates in validation, shared group ids and class
names in file names. The detector reports all four. Read
`outputs/lab_8_1/leak_report.md` and fix the dataset: split first, hash files,
use a group-aware split, and rename files with opaque ids.

### Lab 8.2a - compare imbalance remedies

```bash
uv run python labs/lab_8_2_imbalance_bias/imbalance_experiment.py --smoke
```

The synthetic dataset is 95/5 (normal vs defect). The script trains baseline,
class-weighted loss, weighted sampler, post-split oversampling and
minority-only augmentation. Look at:

- `outputs/imbalance_demo/results.csv` - accuracy, macro-F1 and minority recall.
- `outputs/imbalance_demo/imbalance_results.png` - per-class recall bars.
- `outputs/imbalance_demo/confusion_matrices.json` - raw matrices.
- `outputs/imbalance_demo/findings.md` - the one-paragraph conclusion.

The baseline can look good on accuracy while missing most defects. The best
remedy is the one with the highest minority recall and macro-F1, not necessarily
the highest accuracy.

### Lab 8.2b - slice the errors

After lab 8.2a (use `data/meta.csv` for the full run, `data/smoke/meta.csv` for
the smoke run):

```bash
uv run python labs/lab_8_2_imbalance_bias/slice_analysis.py --meta data/smoke/meta.csv
```

The table shows accuracy, count and a 95% Wilson interval per camera and
lighting slice. A gap wider than 0.10 is flagged. Open
`outputs/lab_8_2/slice_accuracy.png`: wide error bars on small slices are a
warning, not a decoration. The synthetic metadata exists to teach the method;
it is not a claim about real cameras.

### Lab 8.3a - write the model card

```bash
uv run python labs/lab_8_3_ethics_model_card/make_model_card.py
```

Edit `configs/model_card.yaml` first. The renderer checks all eight required
sections: purpose, out of scope, data, metrics, limitations, human oversight,
maintenance and version. The result is `reports/MODEL_CARD.md`. Remove every
example value before using the card for a real model.

### Lab 8.3b - choose a review threshold

```bash
uv run python labs/lab_8_3_ethics_model_card/human_in_the_loop.py
```

`outputs/lab_8_3/review_policy.csv` sweeps thresholds from 0.50 to 0.95. At a
low threshold most predictions are automatic and errors slip through. At a high
threshold more work goes to the reviewer. The plot
`outputs/lab_8_3/review_policy.png` shows the trade-off. Pick the threshold with
the business owner and write it in the model card.

### Lab 8.3c - strip EXIF and GPS

```bash
uv run python labs/lab_8_3_ethics_model_card/strip_exif.py
```

The script creates a demo JPEG with a camera model, author, timestamp and GPS
coordinates, then writes a clean copy to `outputs/lab_8_3/clean/`. Read
`outputs/lab_8_3/privacy_report.md`: it shows the tags before, the GPS location
before, zero tags after and a verification flag. The original is unchanged.

### The audit report

After lab 8.2, run:

```bash
uv run python -m rai.cli audit --run outputs/imbalance_demo --meta data/smoke/meta.csv --out reports
```

`reports/audit_report.md` combines overall metrics, per-class recall, class
balance, slice gaps, leakage findings and recommended actions.
`reports/MODEL_CARD.md` is rendered from `configs/model_card.yaml` (or from
`model_card.yaml` inside the run folder). Add `--data data/smoke` to include the
leakage detectors in the same report.

The case discussion is in
`labs/lab_8_3_ethics_model_card/case_discussion.md` (invoice classifier, 97%
overall, 70% handwritten).

## 8. Configuration

| File | Keys that matter |
|---|---|
| `configs/regularisation.yaml` | `dataset.per_class`, `training.epochs`, `variants`, `smoke.*` |
| `configs/imbalance.yaml` | `dataset.majority`, `dataset.minority`, `training.epochs`, `variants` |
| `configs/audit.yaml` | `slice_gap_threshold` (default 0.10) |
| `configs/model_card.yaml` | eight required sections; every value is rendered |
| `configs/checklist.yaml` | `pillars.<name>[].status` is `pass`, `partial` or `gap` |

Defaults are relative to the module root, so you can run commands from this
folder without changing paths. The CLI also accepts `--gap-threshold` and
`--max-distance` for one-off experiments.

## 9. Troubleshooting

- **Out of memory.** The only GPU use is the tiny CNN. Lower `--batch-size`,
  `--image-size 32`, or run on CPU with `--device cpu` through the library. A
  real OOM is rare here; check that another notebook is not holding the GPU.
- **Windows workers.** Every loader uses `num_workers=0`. Do not raise it inside
  a script without an `if __name__ == "__main__":` guard; Windows spawns new
  processes and can freeze.
- **No images found.** Labs create their data. If you deleted `data/`, rerun the
  lab; the generator writes the split again. `uv run python -m rai.cli smoke` never
  needs an existing dataset.
- **CUDA not available.** Expected on many laptops. `labkit.get_device()` falls
  back to CPU. Mixed precision is enabled only on CUDA.
- **Wrong PyTorch build.** Import errors or `torch.cuda.is_available()` false on
  a GPU machine usually mean a CPU-only wheel. Follow
  [`../../docs/troubleshooting.md`](../../docs/troubleshooting.md).
- **Matplotlib window does not open.** Figures are saved with the Agg backend;
  open the PNG path printed by the lab.
- **`ModuleNotFoundError: rai`.** Run `uv sync --all-packages`
  from this module folder; it installs the local package in editable mode.

## 10. Exercises

1. **Easy - change the regularisation strength.** Set dropout to 0.2 and 0.7 and
   weight decay to 1e-4 and 1e-1. Which combination closes the gap without
   destroying validation accuracy? Hint: edit `run_variant` arguments or add a
   configuration key.
2. **Easy - break the split on purpose.** Move one test image into train and
   rerun `leak_checks.py`. Confirm the duplicate detector finds it. Then remove
   the copy and confirm the finding disappears.
3. **Medium - add a slice.** Add `device_age` to `data/meta.csv` with three
   values and make `slice_analysis.py` group by it. Which slice is weakest? How
   wide is its confidence interval?
4. **Medium - tune the review policy.** Change the synthetic confidence
   distribution so the model is overconfident on errors. Which threshold keeps
   auto-processed accuracy above 0.95? What share goes to review?
5. **Hard - write a real model card.** Take the Module 7 evaluation report for
   your own model, fill every model-card section, and run the audit. Ask a
   classmate to find one claim that the evidence does not support.

## 11. Key ideas recap

- A gap between training and validation performance is the signature of
  overfitting; fix it with data, augmentation, dropout, weight decay or early
  stopping.
- Leakage makes a score look better than reality. Split first, fit statistics on
  train only, hash duplicates and split by group.
- Accuracy hides rare-class failure. Report per-class recall, macro-F1 and the
  confusion matrix, and compare remedies after the split.
- One overall number can hide unequal behaviour. Slice the test set, show the
  count and a confidence interval, and flag large gaps.
- A model card plus a review threshold plus a privacy check turns good
  intentions into decisions a team can audit. Continue with
  [Module 9 - Deep Learning Model Deployment](../module_09_deployment/README.md).

## Interactive Notebooks & Execution Formats

| Lab | Format | Notebook / Entry Point | Rationale |
|---|---|---|---|
| 8.1 Overfitting & leakage | **Hybrid** | [`labs/lab_8_1_overfit_leakage/notebooks/overfitting_regularisation_and_leakage.ipynb`](labs/lab_8_1_overfit_leakage/notebooks/overfitting_regularisation_and_leakage.ipynb) + `overfit_demo.py`, `regularisation_ablation.py`, `leak_checks.py` | Interactive curve comparison, GPU regularisation ablation & leakage A/B |
| 8.2 Class imbalance & slice bias | **Hybrid** | [`labs/lab_8_2_imbalance_bias/notebooks/class_imbalance_and_slice_fairness.ipynb`](labs/lab_8_2_imbalance_bias/notebooks/class_imbalance_and_slice_fairness.ipynb) + `imbalance_experiment.py`, `slice_analysis.py` | 95/5 imbalance remedies on GPU & subgroup Wilson CIs |
| 8.3 Model card, HITL & EXIF privacy | `human_in_the_loop`: **Hybrid** · `make_model_card`/`strip_exif`: Script | [`labs/lab_8_3_ethics_model_card/notebooks/human_in_the_loop_thresholds.ipynb`](labs/lab_8_3_ethics_model_card/notebooks/human_in_the_loop_thresholds.ipynb) + `make_model_card.py`, `human_in_the_loop.py`, `strip_exif.py` | Interactive escalation threshold curve + YAML card & EXIF CLI |

## 12. License and credits

Code is released under the [MIT License](../../docs/LICENSE). The synthetic images
are generated by this repository, so there is no dataset licence to respect.
The lesson structure follows the *AI Models with Python Lessons Handbook*,
Module 8 (Responsible AI Practices). Dataset guidance for optional real data is
in [`docs/DATA.md`](docs/DATA.md).
