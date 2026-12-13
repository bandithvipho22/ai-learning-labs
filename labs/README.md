# Labs — ten module workspaces

Ten self-contained folders, one per handbook module. Each one has its own README,
requirements, Makefile, source package, lesson labs, tests and ignored `data/` and
`outputs/` folders. Start anywhere; start at Module 1 if you are new.

The course overview and the lesson-by-lesson roadmap are in the
[repository README](../README.md).

| # | Folder | Hours | Package | Hardware |
|---|---|---|---|---|
| 1 | [module_01_python](module_01_python) | 5 | `image_folder_inspector` | CPU |
| 2 | [module_02_dl_fundamentals](module_02_dl_fundamentals) | 2 | `dlfund` | 8 GB GPU or CPU |
| 3 | [module_03_dl_workflow](module_03_dl_workflow) | 2 | `blueprint` | CPU |
| 4 | [module_04_image_data](module_04_image_data) | 8 | `imgprep` | CPU |
| 5 | [module_05_statistics](module_05_statistics) | 6 | `imgstats` | CPU |
| 6 | [module_06_cnn_transfer_learning](module_06_cnn_transfer_learning) | 17 | `cnnlab` | 8 GB GPU or CPU |
| 7 | [module_07_evaluation](module_07_evaluation) | 5 | `evaltk` | inference: 8 GB GPU or CPU |
| 8 | [module_08_responsible_ai](module_08_responsible_ai) | 3 | `rai` | 8 GB GPU or CPU |
| 9 | [module_09_deployment](module_09_deployment) | 6 | `serving`, `app` | CPU (GPU optional) |
| 10 | [module_10_capstone](module_10_capstone) | 6 | reference + template | 8 GB GPU or CPU |

## The same five commands everywhere

```bash
uv pip install -r requirements.txt   # or: pip install -r requirements.txt
uv run python -m pytest tests -q    # or: python -m pytest tests -q
```

`uv` is a faster drop-in replacement for pip; see
[`docs/UV.md`](../docs/UV.md). Everything also works with plain pip.

On Windows without `make`, use the plain Python command listed in the module
README. Nothing in the labs requires a POSIX shell.

## Before you begin

Install the shared helper once from the repository root:

```bash
python -m pip install -e shared/   # from labs/
```

Then open the module folder that matches your handbook lesson. The full mapping
is in [docs/handbook-map.md](../docs/handbook-map.md), and the command-by-command
walkthrough is in [docs/WALKTHROUGH.md](../docs/WALKTHROUGH.md).
