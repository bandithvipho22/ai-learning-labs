# Module 1 — Introduction to Python

Set up a reproducible Python environment, scaffold a clean ML project layout,
and practice core Python, NumPy, pandas, dataset classes, and debugging in a
single notebook: [`labs/module_01_python.ipynb`](labs/module_01_python.ipynb).

## Learning Objectives

- Verify Python 3.10+, virtual environment isolation, package versions, and GPU/CPU device selection.
- Create a standard ML project directory layout and starter files (`pyproject.toml`, `.gitignore`, `README.md`).
- Apply typed Python functions, NumPy vectorisation, pandas image metadata audits, `ImagePathDataset`, and systematic debugging.

## Labs Included

All Module 1 labs are organized sequentially inside [`module_01_python.ipynb`](labs/module_01_python.ipynb):

1. **Lab 1.1 — Environment Setup:** Python, virtual environment, package versions, and compute device checks.
2. **Lab 1.2 — Project Management:** Project folder scaffold, starter files, and core Git commands.
3. **Lab 1.3 — Coding Techniques:** Python basics, NumPy vectorisation, pandas audit, `ImagePathDataset`, and debugging.

## Setup & Running

Dependencies are declared in [`pyproject.toml`](pyproject.toml) and managed from the `labs/` workspace root with `uv`:

```bash
cd ..
uv sync --all-packages
uv run jupyter lab
```

To validate the notebook and run checks from `module_01_python/`:

```bash
make test
make lint
```

Sample images are generated locally by `labkit` (see [`docs/DATA.md`](docs/DATA.md)); no external download or GPU is required.
