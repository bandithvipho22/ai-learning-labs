# AI Models with Python — Lab Repository

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](LICENSE)

Hands-on labs for the **AI Models with Python Lessons Handbook** (10 modules,
60 hours). Read a handbook lesson, open the matching folder, and run a lab that
turns the idea into working code — on one **8 GB GPU** or on a plain CPU laptop.

> One story from start to finish: take a folder of photos, build a clean dataset,
> train and evaluate an image classifier, audit it for bias and leakage, and ship
> it as a tested prediction API.

---

## Who this is for

- **Learners** at beginner level with some programming experience in any language.
- **Trainers** who need runnable demonstrations, exercises and a working reference.
- **Teams** who want one shared vocabulary: epoch, batch, logits, loss,
  validation set, confusion matrix, model card.

You do **not** need a GPU to start. Every lab has a CPU smoke mode. A GPU simply
makes the training labs finish in minutes instead of tens of minutes.

---

## How the handbook and this repository work together

| You do this | In this repository |
|---|---|
| Read handbook Module 4, Lesson 4.3 | Open `modules/module_04_image_data/labs/lab_4_3_cleaning_splitting/` |
| Run the lab command from the README | Get figures, CSV files and a report in `outputs/` or `reports/` |
| Do the exercises at the end | Extend the same code; tests show whether it still works |
| Finish Module 10 | Compare your project with `reference_project/` and score it with `verify_submission.py` |

The full mapping of handbook lessons to folders is in
[`docs/handbook-map.md`](docs/handbook-map.md). The handbook PDF is distributed
separately; this repository never contains the PDF.

---

## Hardware and software

| Item | Minimum | Recommended |
|---|---|---|
| Python | 3.10 | 3.11 or 3.12 |
| RAM | 8 GB | 16 GB |
| GPU | none (CPU works) | one NVIDIA GPU with 8 GB |
| Disk | 5 GB | 12 GB (datasets and model outputs) |
| OS | Windows 10, macOS 12, Ubuntu 22.04 | any current version |

**The 8 GB contract.** Every training lab is designed to peak at or below
**6.5 GB** of GPU memory, leaving headroom for the operating system and display.
The shared helpers use mixed precision on CUDA, automatic batch-size back-off on
out-of-memory errors, gradient accumulation, and small image sizes where needed.
On a larger GPU, pass `--simulate-8gb` to make PyTorch behave like an 8 GB card.

Read [`docs/gpu-8gb-guide.md`](docs/gpu-8gb-guide.md) before your first long run.

---

## Quick start in 5 commands

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip && pip install -e shared/
```

Then open your first module:

```bash
cd modules/module_01_python
pip install -r requirements.txt
python labs/lab_1_1_environment_setup/check_env.py
```

> **PyTorch install.** Get the exact command for your operating system and GPU at
> <https://pytorch.org/get-started/locally/>. The command is different for CPU,
> CUDA 12.x and Apple silicon. Do not guess it.

Windows users without `make`: every module README lists the plain
`python ...` equivalent of each `make` target. See
[`docs/setup-windows.md`](docs/setup-windows.md).

---

## Learning path

| # | Module | Hours | What you build | Folder |
|---|---|---|---|---|
| 1 | Introduction to Python | 5 | Environment check, project scaffolder, image-folder inspector | [`module_01_python`](modules/module_01_python) |
| 2 | Deep Learning Fundamentals | 2 | Three ways to solve one task; neural networks from NumPy to PyTorch | [`module_02_dl_fundamentals`](modules/module_02_dl_fundamentals) |
| 3 | Deep Learning Development Workflow | 2 | Problem canvas, annotation agreement, seven-stage pipeline | [`module_03_dl_workflow`](modules/module_03_dl_workflow) |
| 4 | Image Data Preparation | 8 | Clean, split, augment and quality-check an image dataset | [`module_04_image_data`](modules/module_04_image_data) |
| 5 | Statistical Foundations | 6 | Automatic EDA report with distributions and confidence intervals | [`module_05_statistics`](modules/module_05_statistics) |
| 6 | Developing Deep Learning Models | 17 | SmallCNN and ResNet-18 transfer learning, tuning and experiments | [`module_06_cnn_transfer_learning`](modules/module_06_cnn_transfer_learning) |
| 7 | Deep Learning Model Evaluation | 5 | Metrics, confusion matrices, error analysis, model comparison | [`module_07_evaluation`](modules/module_07_evaluation) |
| 8 | Responsible AI Practices | 3 | Overfitting, leakage, imbalance, slices, model card and privacy | [`module_08_responsible_ai`](modules/module_08_responsible_ai) |
| 9 | Deep Learning Model Deployment | 6 | FastAPI image classifier with validation and tests | [`module_09_deployment`](modules/module_09_deployment) |
| 10 | Final Project and Presentation | 6 | Complete reference project, student template, rubric and slides | [`module_10_capstone`](modules/module_10_capstone) |

Modules 1–3 prepare you; 4–5 handle data; 6–7 build and judge the model; 8 keeps
it responsible; 9–10 deliver it.

---

## Repository layout

```text
.
├── modules/                 # ten self-contained module folders
│   └── module_06_cnn_transfer_learning/
│       ├── configs/         # YAML experiment settings
│       ├── labs/            # one folder per handbook lesson
│       ├── src/cnnlab/      # reusable package for this module
│       ├── tests/           # fast CPU tests with synthetic data
│       ├── data/            # downloaded data (ignored by git)
│       └── outputs/         # runs and figures (ignored by git)
├── shared/                  # installable `labkit` helpers used by all modules
├── docs/                    # setup, GPU guide, troubleshooting, handbook map
└── .github/                 # CI, issue and pull request templates
```

Each module is self-contained: it has its own README, requirements, Makefile,
package, tests and data folder. You can start at any module.

---

## Standard commands (every module)

```bash
make setup       # install this module's requirements and shared/labkit
make check-env   # print Python, PyTorch, device and GPU memory
make smoke       # tiny CPU run in under 3 minutes
make test        # fast pytest suite, no network
make lint        # ruff check and format check
make run-all     # the full lab sequence
```

On Windows without `make`, use the equivalent commands in the module README, for
example `python -m pytest tests -q` instead of `make test`.

---

## Datasets

No dataset, model weight or secret is committed. Data is downloaded by code into
`modules/<module>/data/`, which is ignored by git.

| Dataset | Used by | Size | Licence |
|---|---|---|---|
| Synthetic images (generated) | all tests and CI | none | repository code |
| CIFAR-10 | Modules 2, 5, 6 | ~170 MB | MIT (Krizhevsky, 2009) |
| Oxford-IIIT Pet | Modules 4, 6, 7, 8, 9, 10 | ~800 MB | CC BY-SA 4.0 |

Each module's `docs/DATA.md` records the source URL, licence and citation.

---

## FAQ

**Do I need a GPU?** No. Use `--smoke` on CPU. Full training is slower, not
impossible. Module 1, 3, 4 and 5 are CPU-only by design.

**My GPU has 4 GB. What do I do?** Use `--image-size 160` and `--batch-size 16`
where the lab offers them, and expect the smoke budgets to be the realistic
target. The labs are budgeted for 8 GB but degrade gracefully.

**Why does Windows use `num_workers=0`?** Spawning workers inside scripts without
an `if __name__ == "__main__":` guard can freeze on Windows. The shared loader
helper picks safe defaults and every entry point has the guard.

**Can I use my own images?** Yes. Put them in ImageFolder layout
(`root/class_name/image.jpg`) and pass `--data path/to/folder`. Module 4 explains
the minimum counts and the health checklist.

**The notebook has no outputs.** That is deliberate. Run it yourself so you see
the result on your machine. Notebooks are committed with outputs cleared.

**A lab cannot download data.** Check your proxy, or run Module 4's synthetic
option to keep learning. Tests never need the network.

---

## Contributing

Bug reports, clearer explanations and new exercises are welcome. Read
[`CONTRIBUTING.md`](CONTRIBUTING.md), run `make lint` and `make test` in the
module you touched, and describe which handbook lesson the change supports.

---

## License and credits

Code is released under the [MIT License](LICENSE). Datasets keep their own
licences. The course structure follows the *AI Models with Python Lessons
Handbook* (trainer and learner edition, 2026). If you use these labs in teaching,
please cite the repository using [`CITATION.cff`](CITATION.cff).
