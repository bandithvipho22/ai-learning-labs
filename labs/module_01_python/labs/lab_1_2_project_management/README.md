# Lab 1.2 — Project management

**Handbook:** Module 1, Lesson 1.2 (Project management). **Time:** 45 minutes.

Every project gets the same six folders and a short set of starter files. You will build
the layout, learn the five Git commands you actually need, and write a README
that a stranger can follow.

## Run

From `labs/module_01_python`:

```bash
uv run python labs/lab_1_2_project_management/new_project.py --dest image-classifier
```

Preview without writing anything:

```bash
uv run python labs/lab_1_2_project_management/new_project.py --dest image-classifier --dry-run
```

Overwrite starter files in an existing project (your other files are kept):

```bash
uv run python labs/lab_1_2_project_management/new_project.py --dest image-classifier --force
```

Add `--git-init` only when you really want a repository. The default is off, so
classroom demos and tests never create one by accident.

## What you should see

```text
created 11 items in image-classifier
  folder data/raw
  folder data/processed
  folder notebooks
  folder src
  folder models
  folder tests
  file   README.md
  file   .gitignore
  file   pyproject.toml
  ...
```

```text
image-classifier/
├── data/
│   ├── raw/          # original images, never edited
│   └── processed/    # cleaned copies
├── notebooks/        # exploration and plots
├── src/              # reusable .py modules
├── models/           # saved weights, ignored by Git
├── tests/            # fast checks
├── .gitignore
├── README.md
└── pyproject.toml
```

## Git in five commands

Git is a time machine for your folder. A **commit** is a labelled snapshot. You
can return to any snapshot, and a branch lets you try an idea without disturbing
the main line.

```bash
git init                              # start tracking this folder
git add .                             # stage everything that changed
git commit -m "Add dataset loader"    # save a snapshot with a message
git log --oneline                     # see the history, newest first
git checkout -b experiment-augment    # try an idea on a separate branch
```

Useful extras:

```bash
git status                 # what changed? stage it or leave it
git diff                   # exact lines changed but not yet staged
git switch main            # go back to the main branch
git switch experiment-augment
git merge experiment-augment
```

On Windows PowerShell the commands are identical. If Git is not installed,
get it from <https://git-scm.com/downloads> and reopen the terminal.

### Branches in one minute

A branch is a movable label on a commit. `git checkout -b experiment-augment`
creates the label and switches to it. Commits made there do not change `main`.
When the experiment works, merge it; when it does not, switch back and delete the
branch. The main line stays clean either way.

### What makes a good commit message

```text
Add image scanner and CSV writer
Fix zero-byte file crash in scan_image
Document the class folder layout in README
```

- Start with a verb: Add, Fix, Update, Remove, Document.
- Say what changed, not "stuff" or "final".
- Keep the first line under about 60 characters.
- One idea per commit. Commit small and often.

Bad: `final_v2_REAL_final`, `changes`, `asdf`.
Good: `Add validation split to loader`.

## The README checklist

A stranger should be able to run your project without asking you a question.
Your README needs:

- [ ] What the project does, in two sentences.
- [ ] How to install: the venv commands and `uv sync --all-packages`.
- [ ] How to run: one command for training, one for the app or report.
- [ ] Where the data comes from, its licence, and any privacy limits.
- [ ] A results table with date, model name and the number that matters.
- [ ] The folder layout, one line per folder.
- [ ] Known limitations: what the model does badly.

The scaffolder writes a starter README with those headings. Fill them in before
you invite someone to try the project.

## Sample walk-through

1. Create and enter the project:

   ```bash
   uv run python labs/lab_1_2_project_management/new_project.py --dest image-classifier
   cd image-classifier
   ```

2. Start Git and make the first snapshot:

   ```bash
   git init
   git add .
   git commit -m "Create standard project layout"
   ```

3. Change the README title line, then look at the difference:

   ```bash
   git diff
   git add README.md
   git commit -m "Describe the image classifier project"
   git log --oneline
   ```

4. Try an idea on a branch:

   ```bash
   git checkout -b experiment-readme
   # edit README.md
   git add README.md
   git commit -m "Add results table"
   git switch main
   ```

   The README on `main` does not contain the experiment. Switch back to the
   branch and it reappears. That is the whole trick.

5. Check what Git ignores:

   ```bash
   git status
   ```

   `data/raw/`, `models/*.pt` and `.venv/` should not appear as untracked
   content because `.gitignore` excludes them. Large files belong in storage,
   not in Git history.

## Why the folders are separated

| Folder | Job | Rule |
|---|---|---|
| `data/raw` | original files | never edit in place |
| `data/processed` | cleaned copies | can be rebuilt from raw + code |
| `notebooks` | exploration | not the source of truth |
| `src` | importable code | functions you run again |
| `models` | weights | ignored by Git |
| `tests` | fast checks | no network, no full training |

"Raw data is sacred, code is reusable, results are disposable. Git remembers
every version."

## Exercises

1. Scaffold a second project, make two commits, create a branch, change one
   line, and switch back. Write down what `git log --oneline` shows on each
   branch.
2. Add a `configs/` folder to the scaffold and a `config.yaml` with `seed: 42`.
   Update the README layout section to match.
3. Break the README checklist: remove the data section, then ask a partner to
   run the project. Fix the first thing they cannot answer.
