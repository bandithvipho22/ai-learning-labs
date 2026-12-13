# Module 1 — Introduction to Python

[![Python](https://img.shields.io/badge/python-3.10%2B-1f4e79)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-c55a11)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-70ad47)](../../docs/LICENSE)

Set up a reproducible Python environment, scaffold a project anyone can run, and
write the small Python toolkit that every later module uses — finishing with an
image-folder inspector that scans files and reports classes, formats, sizes and
problems.

---

## What you will learn

- **Lesson 1.1 — Environment setup.** Create an isolated virtual environment,
  install packages, freeze them into `requirements.txt`, and verify the machine
  with a PASS/WARN/FAIL table that includes GPU name and memory.
- **Lesson 1.2 — Project management.** Lay out `data/`, `notebooks/`, `src/`,
  `models/` and `tests/`; use the five Git commands, branches and good commit
  messages; write a README a stranger can follow.
- **Lesson 1.3 — Coding techniques.** Use lists, dictionaries, functions and
  classes; build an `ImagePathDataset` with `__len__` and `__getitem__`;
  vectorise with NumPy; group image metadata with pandas; debug five real error
  types from the bottom of the traceback.

---

## Prerequisites and hardware

- **Python 3.10 or newer** (tested on 3.13).
- `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pillow`, `torch` and
  `torchvision`; `pytest` and `ruff` for checks.
- **No GPU needed.** This module never trains a model. It runs on a CPU laptop,
  and every command finishes in seconds to a couple of minutes.
- An 8 GB GPU is useful only because Module 2 follows; the environment checker
  reports it when present.

---

## Quick start in five commands

```bash
git clone https://github.com/your-org/ai-models-with-python-labs.git
cd ai-models-with-python-labs
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
cd labs/module_01_python && python -m pip install -r requirements.txt
```

Then run the smoke check and the first lab:

```bash
python -m image_folder_inspector.cli smoke
python labs/lab_1_1_environment_setup/check_env.py
```

Windows PowerShell without `make`, same commands:

```powershell
cd labs\module_01_python
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m ruff check .
python -m ruff format --check .
python -m image_folder_inspector.cli smoke
```

If PowerShell blocks activation, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. See
[`docs/setup-windows.md`](../../docs/setup-windows.md).

---

## Project structure

```text
module_01_python/
├── README.md                  # this file
├── requirements.txt           # tested lower bounds + editable shared labkit + this package
├── pyproject.toml             # makes `python -m image_folder_inspector.cli` work after install
├── Makefile                   # setup, check-env, smoke, test, lint, run-all, notebooks, clean
├── configs/
│   └── inspector.yaml         # default path, extensions and min image side
├── docs/
│   └── DATA.md                # where the sample images come from and their licence
├── data/                      # generated sample images (ignored by git)
├── outputs/                   # CSV, JSON and PNG results (ignored by git)
├── src/image_folder_inspector/
│   ├── __init__.py            # public exports
│   ├── scan.py                # read image metadata, write the CSV
│   ├── stats.py               # class, format, size and problem summaries
│   ├── sample_data.py         # synthetic ImageFolder generator, no downloads
│   └── cli.py                 # sample / scan / smoke verbs
├── labs/
│   ├── run_all.py             # runs labs 1.1–1.3 and the inspector smoke scan
│   ├── lab_1_1_environment_setup/
│   │   ├── README.md
│   │   └── check_env.py
│   ├── lab_1_2_project_management/
│   │   ├── README.md
│   │   └── new_project.py
│   └── lab_1_3_coding_techniques/
│       ├── README.md
│       ├── basics.py
│       ├── oop_dataset.py
│       ├── numpy_pandas.py
│       ├── notebooks/
│       │   ├── basics.ipynb
│       │   ├── oop_dataset.ipynb
│       │   └── numpy_pandas.ipynb
│       ├── run_notebooks.py
│       └── debugging/
│           ├── README.md
│           ├── broken/        # five scripts that fail on purpose
│           └── solutions/     # fixed versions, checked by pytest
└── tests/
    ├── conftest.py            # puts src on sys.path
    ├── test_scan.py
    ├── test_stats.py
    ├── test_cli.py
    ├── test_debugging.py
    ├── test_check_env.py
    ├── test_lab_1_2.py
    └── test_lab_1_3.py
```

---

## Lab index

| Lab | Handbook lesson | Command | Time (GPU / CPU) | Peak memory |
|---|---|---|---|---|
| 1.1 Environment setup | 1.1 | `python labs/lab_1_1_environment_setup/check_env.py` | same / < 10 s | < 200 MB |
| 1.2 Project management | 1.2 | `python labs/lab_1_2_project_management/new_project.py --dest image-classifier` | same / < 5 s | < 100 MB |
| 1.3 Coding techniques | 1.3 | `python labs/lab_1_3_coding_techniques/numpy_pandas.py` | same / 5–20 s | < 300 MB |
| 1.3 Debugging | 1.3 | `python labs/lab_1_3_coding_techniques/debugging/broken/shape_error.py` | same / < 1 s | < 100 MB |
| Inspector demo | project | `python -m image_folder_inspector.cli smoke` | same / 5–15 s | < 300 MB |

GPU times are the same: this module is CPU-only by design.

---

## Step-by-step instructions

### The image-folder inspector

The module project scans a folder in ImageFolder layout:

```text
data/sample/
├── train/
│   ├── cat/  cat_0000.png ...
│   ├── dog/  dog_0000.png ...
│   └── bird/ bird_0000.png ...
├── val/
└── test/
```

Generate sample images and scan them in one command:

```bash
python -m image_folder_inspector.cli smoke
```

Or run the two steps separately:

```bash
python -m image_folder_inspector.cli sample --root data/sample --per-class 8 --size 96
python -m image_folder_inspector.cli scan --path data/sample --out outputs/summary.csv
```

The scan writes:

- `outputs/summary.csv` — one row per file with columns
  `file, class, format, width, height, mode, bytes, problem`
- `outputs/summary.json` — counts per class, formats, size statistics and
  problem counts

Example terminal summary:

```text
Image folder summary
  images        : 27 (25 readable, 3 problems)
  classes       : {'bird': 8, 'cat': 10, 'dog': 9}
  formats       : {'png': 27}
  problems      : {'tiny': 1, 'unreadable': 1, 'zero bytes': 1}
  width  (px)   : min 8 / median 96 / max 96
  ...
```

`problem` is empty for healthy images. The sample generator deliberately adds a
zero-byte file, a truncated PNG and an 8-pixel image so the report has something
real to show.

---


### Lab 1.1 — Environment setup

```bash
python labs/lab_1_1_environment_setup/check_env.py
```

Look at the `Result` and `Fix hint` columns. `PASS` needs nothing. `WARN` is
usually a CPU-only laptop (CUDA, GPU) and is safe. `FAIL` means Python is older
than 3.10 or PyTorch cannot be imported. Exit code is `0` with warnings and `1`
with a failure; `--strict` turns warnings into exit code `1`.

### Lab 1.2 — Project management

```bash
python labs/lab_1_2_project_management/new_project.py --dest demo --dry-run
python labs/lab_1_2_project_management/new_project.py --dest demo
```

`--dry-run` prints the plan and writes nothing. The real run creates `demo/`
with `data/raw`, `data/processed`, `notebooks`, `src`, `models`, `tests`,
`README.md`, `.gitignore` and `requirements.txt`. Read the lab README for the
five Git commands, branching, good commit messages, the README checklist and a
sample walk-through. The scaffolder does **not** run `git init` unless you pass
`--git-init`.

### Lab 1.3 — Coding techniques

```bash
python labs/lab_1_3_coding_techniques/basics.py
python labs/lab_1_3_coding_techniques/oop_dataset.py
python labs/lab_1_3_coding_techniques/numpy_pandas.py
```

Expected outputs:

- `basics.py`: total images 1090, a rare bird class, squares, a flattened list,
  brightness stats, counter 6.
- `oop_dataset.py`: dataset length, first and last path, class counts.
- `numpy_pandas.py`: `outputs/lab_1_3/metadata.csv` and
  `outputs/lab_1_3/vectorisation_benchmark.png`; printed groupby table and a
  speed-up figure in the terminal.

Notebooks carry the same material with cleared outputs:

```bash
make notebooks
python labs/lab_1_3_coding_techniques/run_notebooks.py
```

Executed copies go to `outputs/lab_1_3/notebooks/`. Without `nbclient`, the
script prints the optional install command and exits `0`.

Debugging:

```bash
python labs/lab_1_3_coding_techniques/debugging/broken/name_error.py
python labs/lab_1_3_coding_techniques/debugging/solutions/name_error.py
```

Start with `labs/lab_1_3_coding_techniques/debugging/README.md`. It maps each
error to a symptom, a likely cause, a first move and the fixed file.

### Terminal basics

> **Terminal basics box**
>
> | Task | PowerShell (Windows) | macOS / Linux |
> |---|---|---|
> | Where am I? | `pwd` | `pwd` |
> | List files | `ls` or `dir` | `ls` |
> | Change folder | `cd labs\module_01_python` | `cd labs/module_01_python` |
> | Go up one level | `cd ..` | `cd ..` |
> | Go home | `cd $HOME` | `cd ~` |
> | Activate the venv | `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
> | Leave the venv | `deactivate` | `deactivate` |
> | Python version | `python --version` | `python --version` |
> | Run a module | `python -m image_folder_inspector.cli smoke` | same |
> | Stop a running command | `Ctrl+C` | `Ctrl+C` |
> | Clear the screen | `clear` or `cls` | `clear` |
>
> Paths use `\` on Windows and `/` on macOS/Linux. Inside Python use
> `pathlib.Path` and let it pick the separator. If `python` opens the Microsoft
> Store, turn off the `python.exe` app execution alias or use `py -3`.

### Debugging checklist

Use this every time a lab fails:

1. **Read the last line of the traceback.** It names the error and the message.
2. **Find the last line of your own file in the traceback.** That is the line to
   inspect; library frames above it are usually consequences.
3. **Print types and shapes.** `print(type(x))`, `print(getattr(x, "shape", None))`.
4. **Reproduce small.** Run the failing operation on one item or a 2×2 array.
5. **Check the working folder and paths.** `print(Path.cwd())` and
   `print(Path("data/sample").resolve())`.
6. **Check the environment after an import error.** Activate `.venv` and run
   `check_env.py`.
7. **Change one thing at a time.** Re-run. Keep the last command in your shell
   history.
8. **Search the exact message last**, after you have read the traceback, and
   check that the answer matches your Python and package versions.

The five broken scripts in `labs/lab_1_3_coding_techniques/debugging/broken/`
are practice for steps 1–3.

### Make targets

```bash
make setup       # pip install -r requirements.txt
make check-env   # run the environment table
make smoke       # synthetic sample + scan, under a minute
make test        # pytest, no network
make lint        # ruff check and format check
make run-all     # all three labs + inspector smoke
make notebooks   # execute the notebooks if nbclient exists
```

On Windows without `make`, use the plain `python ...` commands above.

---

## Configuration

`configs/inspector.yaml` holds defaults for `scan`; command-line flags win.

| Key | Meaning | Default |
|---|---|---|
| `data.path` | ImageFolder root to scan | `data/sample` |
| `data.extensions` | File extensions treated as images | `.png .jpg .jpeg .bmp .webp` |
| `image.min_side` | Shorter side below this is flagged `tiny` | `16` |
| `output.csv` | Destination CSV | `outputs/summary.csv` |

Relative config paths are resolved against the module folder. Explicit CLI paths
are resolved against the folder you run from.

---

## Troubleshooting

| Problem | What to do |
|---|---|
| `ModuleNotFoundError: image_folder_inspector` | Install the module from its folder: `python -m pip install -e .` (already included in `requirements.txt`). |
| `ModuleNotFoundError: labkit` | Install the shared package: `python -m pip install -e ../shared`. |
| Wrong Python or missing packages | Activate `.venv`; the prompt must start with `(.venv)`. Run `python labs/lab_1_1_environment_setup/check_env.py`. |
| CUDA is missing | Expected on CPU laptops. This module needs no GPU; use the smoke commands. See [`docs/troubleshooting.md`](../../docs/troubleshooting.md). |
| Wrong PyTorch build | Reinstall from the selector at <https://pytorch.org/get-started/locally/>. A `+cpu` suffix is correct for a CPU-only machine. |
| Slow first plot | Matplotlib builds its font cache once. Later plots are faster. |
| Notebook kernel missing | `python -m pip install nbclient ipykernel`, then `make notebooks`. |
| Windows path error with `\` | Use `pathlib.Path`; never build paths with string `+`. |
| `make` not found | Use the PowerShell equivalents in the Quick start section. |

Out-of-memory is not expected here: no training happens and peak memory stays
under a few hundred MB.

---

## Exercises

1. **Easy — add a format filter.** Add `--format PNG` to `scan` so the CSV keeps
   only one image format. Hint: filter in `scan_folder`, add a CLI flag, add a
   test.
2. **Medium — class balance warning.** In the summary, print `WARN` when the
   largest class has more than twice the images of the smallest. Add a unit test
   with a hand-built record list.
3. **Medium — scaffold a `configs/` folder.** Extend `new_project.py` with a
   `configs/config.yaml` containing `seed: 42`, a `src/train.py` starter script
   that reads it, and update the test that counts scaffold items.
4. **Hard — debugger practice.** Run `python -m pdb` on one broken script, set a
   breakpoint before the failing line, print the variables, then step into the
   error. Write three sentences on what the debugger showed that the traceback
   did not.
5. **Hard — inspect your own photos.** Point `scan` at a folder of your images
   (copy them into `data/my_photos/<label>/`). Find every broken file, explain
   one `problem` value, and add an `--allow-extensions` option to accept `.gif`.

---

## Key ideas recap

- One virtual environment per project, rebuilt from `requirements.txt`, keeps
  packages from fighting.
- Separate raw data, notebooks, reusable code, models and tests; use Git
  snapshots and branches instead of `final_v2_REAL_final`.
- Functions package ideas and classes bundle data with behaviour — the exact
  shape of a PyTorch `Dataset` and `nn.Module`.
- NumPy works on whole arrays at once; images are arrays, and vectorisation is
  why deep learning is practical.
- Debug from the bottom of the traceback, shrink the input, change one thing.

**Next:** [Module 2 — Deep Learning Fundamentals](../module_02_dl_fundamentals/)
turns these tools into neurons, layers and four architectures.

---

## License and credits

Code is released under the [MIT License](../../docs/LICENSE). The course structure
follows the *AI Models with Python Lessons Handbook* (Module 1, Lessons 1.1–1.3).
Sample images are generated by `labkit` and carry the repository licence; see
[`docs/DATA.md`](docs/DATA.md). PyTorch, NumPy, pandas, Pillow and scikit-learn
keep their own licences.
