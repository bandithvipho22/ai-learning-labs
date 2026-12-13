# Lab 1.1 — Environment setup

**Handbook:** Module 1, Lesson 1.1 (Environment setup). **Time:** 15 minutes.

You will check the interpreter, virtual environment, packages, and GPU in one
command. The report has a fix hint beside every warning or failure, so a broken
environment becomes a short to-do list instead of a mystery.

## Run

From `labs/module_01_python`:

```bash
uv run python labs/lab_1_1_environment_setup/check_env.py
```

Useful options:

```bash
uv run python labs/lab_1_1_environment_setup/check_env.py --json
uv run python labs/lab_1_1_environment_setup/check_env.py --strict
```

`--json` prints machine-readable rows. `--strict` returns exit code 1 when any
row is a WARN, which is handy in CI.

## What you should see

A table with one row per check:

```text
Check               Result  Detail                          Fix hint
------------------  ------  ------------------------------  --------
Python              PASS    3.13.14 (CPython)               -
Virtual environment PASS    C:\...\ai-model-learning\.venv  -
torch               PASS    2.15.0+cpu                      -
CUDA                WARN    not available                   ...
GPU                 WARN    none visible; CPU mode ...      ...
```

**Exit codes.** `0` means there is no FAIL. `1` means at least one FAIL, or any
WARN when you passed `--strict`. A CPU-only laptop normally shows WARN rows for
CUDA and GPU; that is expected and does not stop the labs.

## What each row means

| Row | Why it matters |
|---|---|
| Python | The course needs 3.10 or newer. Older versions miss syntax used in later modules. |
| Virtual environment | A private package folder per project; stops two projects from fighting. |
| numpy, pandas, matplotlib | Tables, arrays and plots. |
| scikit-learn | Classical baselines in Module 2. |
| pillow | Reads image headers for the inspector. |
| torch, torchvision | Deep learning and datasets. A `+cpu` suffix means the CPU build. |
| CUDA / MPS | The GPU path. Missing is fine; every lab has a CPU smoke run. |
| GPU | Name and total memory when one is visible. |

## Exercises

1. Deactivate the environment and run the script again. Which rows change, and
   why? Reactivate it afterwards.
2. Run with `--strict` on a CPU laptop. What exit code do you get, and which row
   caused it?
3. Add a check for `pytest` and `ruff` to `collect_checks()`. Return WARN when
   either is missing, with the command that installs it.
