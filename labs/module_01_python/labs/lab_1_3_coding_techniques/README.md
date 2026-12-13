# Lab 1.3 — Coding techniques

**Handbook:** Module 1, Lesson 1.3 (Coding techniques). **Time:** 3 hours.

A compact Python toolkit: collections and functions, a class with `__len__` and
`__getitem__`, NumPy vectorisation, a pandas groupby, and five bugs you will meet
again in every deep learning project.

## Files

| File | What it teaches |
|---|---|
| `basics.py` | lists, dictionaries, loops, functions, a small class |
| `oop_dataset.py` | `ImagePathDataset` with `__len__` and `__getitem__` |
| `numpy_pandas.py` | loop vs NumPy benchmark, pandas groupby on image metadata |
| `notebooks/*.ipynb` | the same ideas as notebooks with cleared outputs |
| `debugging/broken/` | five scripts, each with one real error |
| `debugging/solutions/` | fixed versions with clear errors and checks |
| `run_notebooks.py` | executes the notebooks with nbclient when installed |

## Run

From `labs/module_01_python`:

```bash
python labs/lab_1_3_coding_techniques/basics.py
python labs/lab_1_3_coding_techniques/oop_dataset.py
python labs/lab_1_3_coding_techniques/numpy_pandas.py
```

Execute the notebooks (optional; needs `nbclient` and `ipykernel`):

```bash
make notebooks
python labs/lab_1_3_coding_techniques/run_notebooks.py
```

The run writes executed copies to `outputs/lab_1_3/notebooks/` and leaves the
committed notebooks untouched. With nbclient missing, the script explains how to
install it and exits successfully.

## What you should see

`basics.py` prints the rare-class loop, squares, a flattened list, a brightness
summary and a counter value of 6.

`oop_dataset.py` creates a synthetic folder if needed and prints the dataset
length, the first and last path, and class counts. `dataset[0]` returns a
`Path`; with a `transform`, it returns whatever the transform returns.

`numpy_pandas.py` writes:

- `outputs/lab_1_3/metadata.csv` — file, label, width, height, brightness
- `outputs/lab_1_3/vectorisation_benchmark.png` — loop versus NumPy timing

It also prints the per-label mean brightness table. The speed-up varies by
machine; the point is the order of magnitude, not the exact number.

## The debugging folder

Start with `debugging/README.md`. Run a broken script, read the **last line** of
the traceback, find the last line of your own file in the traceback, print the
types and shapes, then open the matching solution. The pytest suite runs all
five solutions and checks that the broken scripts fail with the documented error.

```bash
python labs/lab_1_3_coding_techniques/debugging/broken/shape_error.py
python labs/lab_1_3_coding_techniques/debugging/solutions/shape_error.py
python -m pytest tests/test_debugging.py -q
```

## Why this matters for AI

A PyTorch `Dataset` is exactly `ImagePathDataset` plus tensor conversion. NumPy
vectorisation is why a batch of 32 images moves through a network in one call
instead of 32 loops. `groupby` is how you check class balance before training.
Debugging from the bottom of the traceback is the single fastest way to fix the
errors you will see in Modules 2–10.

## Exercises

1. Add `median(values)` to `basics.py` without NumPy, then check it against
   `statistics.median`. What should it do with an even-length list?
2. Extend `ImagePathDataset` with `split_counts()` that counts `train`, `val`
   and `test` files from the path. Add a test for it.
3. Break `broken/index_error.py` in a different way (a negative index that is
   too large). Which error do you get, and how does the message differ?
