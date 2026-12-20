#!/usr/bin/env python3
"""Score a capstone submission without a GPU, a network or a training run.

Usage (from the module folder)::

    python scripts/verify_submission.py final_project
    python scripts/verify_submission.py final_project --run-tests
    python scripts/verify_submission.py path/to/project --min-score 80

The script checks six areas with the same weights as ``docs/RUBRIC.md``:

======================  ======
Required files             20
README and reproducibility 25
Tests                      20
Model metadata             15
Evaluation report          10
Model card and hygiene     10
======================  ======

It reads files by default. ``--run-tests`` additionally runs the project's
pytest suite (fast tests only; no downloads are performed by the script).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MODULE_ROOT = SCRIPT_DIR.parent

REQUIRED_FILES = [
    "README.md",
    "pyproject.toml",
    "Makefile",
    "configs/smallcnn.yaml",
    "configs/resnet18.yaml",
    "data/.gitkeep",
    "notebooks/01_eda.ipynb",
    "notebooks/02_experiments.ipynb",
    "src/data.py",
    "src/models.py",
    "src/train.py",
    "src/evaluate.py",
    "src/tune.py",
    "src/utils.py",
    "models/.gitkeep",
    "models/model_meta.json",
    "app/main.py",
    "tests/test_data.py",
    "tests/test_model.py",
    "tests/test_api.py",
    "reports/evaluation_report.md",
    "reports/model_card.md",
    "reports/experiment_log.csv",
    "reports/figures/.gitkeep",
    "docs/LIMITATIONS.md",
    "docs/RUBRIC.md",
    "docs/presentation.md",
]

README_SECTIONS = [
    ("overview", r"overview|what this is|at a glance|summary"),
    ("problem", r"problem|purpose|question|objective"),
    ("data", r"data|dataset"),
    ("method", r"method|approach|model|pipeline"),
    ("results", r"results|performance|metrics"),
    ("quick start", r"quick start|getting started|install|usage|how to run"),
    ("structure", r"project structure|structure|layout|folder"),
    ("reproducibility", r"reproducib|reproduce|seeds|versions"),
    ("limitations", r"limitation|limits|caveat"),
    ("license", r"license|licence|credits"),
]

WEIGHTS = {
    "files": 20.0,
    "readme": 25.0,
    "tests": 20.0,
    "metadata": 15.0,
    "report": 10.0,
    "responsible": 10.0,
}

WEIGHT_SUFFIXES = {".pt", ".pth", ".onnx", ".ckpt", ".safetensors"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
MAX_FILE_BYTES = 5 * 1024 * 1024


@dataclass
class CheckResult:
    """One scored criterion."""

    name: str
    weight: float
    earned: float
    detail: str

    @property
    def passed(self) -> bool:
        """Return true when at least 80% of the weight was earned."""
        return self.earned >= 0.8 * self.weight


def read_text(path: Path) -> str:
    """Read a UTF-8 text file, returning an empty string when missing."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def check_files(project: Path) -> CheckResult:
    """Check that the standard project layout is present."""
    missing = [name for name in REQUIRED_FILES if not (project / name).exists()]
    found = len(REQUIRED_FILES) - len(missing)
    earned = WEIGHTS["files"] * found / len(REQUIRED_FILES)
    detail = f"{found}/{len(REQUIRED_FILES)} files"
    if missing:
        detail += "; missing: " + ", ".join(missing[:6])
        if len(missing) > 6:
            detail += f" (+{len(missing) - 6} more)"
    return CheckResult("Required files", WEIGHTS["files"], earned, detail)


def check_readme(project: Path) -> CheckResult:
    """Check the twelve-section README standard by heading keywords."""
    text = read_text(project / "README.md")
    if not text:
        return CheckResult("README sections", WEIGHTS["readme"], 0.0, "README.md is missing")

    headings = re.findall(r"(?m)^#{1,4}\s+(.+)$", text)
    joined = "\n".join(headings).lower()
    found: list[str] = []
    missing: list[str] = []
    for name, pattern in README_SECTIONS:
        if re.search(pattern, joined, flags=re.IGNORECASE):
            found.append(name)
        else:
            missing.append(name)

    preamble = text.split("\n## ", 1)[0]
    if "overview" in missing and len(preamble) > 200:
        found.append("overview")
        missing.remove("overview")

    earned = WEIGHTS["readme"] * len(found) / len(README_SECTIONS)
    detail = f"{len(found)}/{len(README_SECTIONS)} sections"
    if missing:
        detail += "; missing: " + ", ".join(missing)
    if "TODO" in text.upper():
        earned *= 0.5
        detail += "; contains TODO placeholders (50% cap)"
    return CheckResult("README sections", WEIGHTS["readme"], earned, detail)


def _static_test_check(project: Path) -> tuple[float, str]:
    """Check test files, test counts and module-level skips."""
    files = ["tests/test_data.py", "tests/test_model.py", "tests/test_api.py"]
    total_tests = 0
    skipped: list[str] = []
    missing: list[str] = []
    for name in files:
        path = project / name
        if not path.exists():
            missing.append(name)
            continue
        text = read_text(path)
        total_tests += len(re.findall(r"(?m)^\s*def test_", text))
        if "allow_module_level=True" in text:
            skipped.append(name)
    if missing:
        return 0.0, "missing test files: " + ", ".join(missing)
    if skipped:
        return 0.0, "module-level skip still present in: " + ", ".join(skipped)
    if total_tests < 6:
        return WEIGHTS["tests"] * total_tests / 6.0, f"only {total_tests} tests (need 6+)"
    return WEIGHTS["tests"], f"{total_tests} test functions in 3 files (static check)"


def _run_tests(project: Path, timeout: int = 300) -> tuple[float, str]:
    """Run pytest inside the project and score it."""
    command = [sys.executable, "-m", "pytest", "tests", "-q", "-o", "addopts="]
    try:
        result = subprocess.run(
            command,
            cwd=project,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0.0, f"pytest timed out after {timeout}s"
    output = (result.stdout + "\n" + result.stderr).strip()
    passed = re.search(r"(\d+)\s+passed", output)
    count = int(passed.group(1)) if passed else 0
    if result.returncode == 0 and count > 0:
        return WEIGHTS["tests"], f"{count} tests passed"
    tail = output.splitlines()[-1] if output else "no output"
    return 0.0, f"pytest failed (exit {result.returncode}): {tail[:160]}"


def check_tests(project: Path, run_tests: bool) -> CheckResult:
    """Check the test suite statically, or run it when requested."""
    if run_tests:
        earned, detail = _run_tests(project)
    else:
        earned, detail = _static_test_check(project)
    return CheckResult("Tests", WEIGHTS["tests"], earned, detail)


def check_metadata(project: Path) -> CheckResult:
    """Validate ``models/model_meta.json`` field by field."""
    path = project / "models" / "model_meta.json"
    if not path.exists():
        return CheckResult("Model metadata", WEIGHTS["metadata"], 0.0, "model_meta.json is missing")
    try:
        meta = json.loads(read_text(path))
    except json.JSONDecodeError as exc:
        return CheckResult("Model metadata", WEIGHTS["metadata"], 0.0, f"invalid JSON: {exc}")
    if not isinstance(meta, dict):
        return CheckResult("Model metadata", WEIGHTS["metadata"], 0.0, "top level is not an object")

    unit = WEIGHTS["metadata"] / 6.0
    earned = 0.0
    notes: list[str] = []

    earned += unit
    classes = meta.get("classes")
    if (
        isinstance(classes, list)
        and len(classes) >= 2
        and all(isinstance(item, str) and "TODO" not in item.upper() for item in classes)
    ):
        earned += unit
    else:
        notes.append("classes")

    image_size = meta.get("image_size")
    if isinstance(image_size, int) and image_size > 0:
        earned += unit
    else:
        notes.append("image_size")

    normalisation = meta.get("normalization")
    if (
        isinstance(normalisation, dict)
        and isinstance(normalisation.get("mean"), list)
        and isinstance(normalisation.get("std"), list)
        and len(normalisation["mean"]) == 3
        and len(normalisation["std"]) == 3
        and all(isinstance(value, (int, float)) for value in normalisation["mean"])
        and all(isinstance(value, (int, float)) for value in normalisation["std"])
    ):
        earned += unit
    else:
        notes.append("normalization")

    created = str(meta.get("created_utc", ""))
    if (
        meta.get("dataset")
        and created
        and "TODO" not in created.upper()
        and isinstance(meta.get("seed"), int)
    ):
        earned += unit
    else:
        notes.append("dataset/created_utc/seed")

    digest = str(meta.get("checkpoint_sha256", ""))
    metrics = meta.get("metrics")
    if re.fullmatch(r"[0-9a-fA-F]{64}", digest) and isinstance(metrics, dict) and metrics:
        earned += unit
    else:
        notes.append("checkpoint_sha256/metrics")

    detail = "all fields valid" if not notes else "invalid or missing: " + ", ".join(notes)
    return CheckResult("Model metadata", WEIGHTS["metadata"], earned, detail)


def _section(text: str, name: str) -> str:
    """Return the text under a heading, up to the next heading."""
    pattern = re.compile(rf"(?ims)^#+\s*{re.escape(name)}.*?$\n(.*?)(?=^#+\s|\Z)")
    match = pattern.search(text)
    return match.group(1) if match else ""


def check_report(project: Path) -> CheckResult:
    """Check intervals, per-class metrics, confusion matrix and error analysis."""
    text = read_text(project / "reports" / "evaluation_report.md")
    if not text:
        return CheckResult(
            "Evaluation report", WEIGHTS["report"], 0.0, "evaluation_report.md is missing"
        )
    if "TODO" in text.upper():
        return CheckResult(
            "Evaluation report",
            WEIGHTS["report"],
            0.0,
            "report still contains TODO placeholders",
        )

    unit = WEIGHTS["report"] / 5.0
    earned = 0.0
    notes: list[str] = []

    lower = text.lower()
    if ("95%" in text or "confidence interval" in lower) and re.search(
        r"\d+(?:\.\d+)?\s*%[^\n]{0,40}\d+(?:\.\d+)?\s*%", text
    ):
        earned += unit
    else:
        notes.append("no numeric 95% interval")

    if all(word in lower for word in ("precision", "recall", "f1", "support")):
        earned += unit
    else:
        notes.append("per-class table")

    if "confusion matrix" in lower:
        earned += unit
    else:
        notes.append("confusion matrix")

    if "error analysis" in lower or "misclassified" in lower:
        earned += unit
    else:
        notes.append("error analysis")

    if (
        "test" in lower
        and re.search(r"\b\d+\b", text)
        and ("reproduce" in lower or "python -m src.evaluate" in lower)
    ):
        earned += unit
    else:
        notes.append("test size or reproduction command")

    detail = (
        "interval, per-class, matrix, errors, reproduction"
        if not notes
        else "missing: " + ", ".join(notes)
    )
    return CheckResult("Evaluation report", WEIGHTS["report"], earned, detail)


def _hygiene(project: Path) -> tuple[float, str]:
    """Check that data, weights and large files are not tracked by git."""
    try:
        inside = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=project,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 5.0, "git unavailable; hygiene not judged"
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return 5.0, "not a git work tree; hygiene not judged"

    try:
        tracked = subprocess.run(
            ["git", "ls-files", "--full-name", "--", "."],
            cwd=project,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=project,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 5.0, "git failed; hygiene not judged"
    if tracked.returncode != 0:
        return 5.0, "git ls-files failed; hygiene not judged"

    files = [line.strip() for line in tracked.stdout.splitlines() if line.strip()]
    if not files:
        return 5.0, "no tracked files for this project (local run); hygiene not penalised"

    repo_root = Path(root.stdout.strip()) if root.returncode == 0 else project
    try:
        prefix = project.resolve().relative_to(repo_root.resolve())
    except ValueError:
        prefix = Path()
    problems: list[str] = []
    for relative in files:
        name = Path(relative)
        if prefix.parts and name.parts[: len(prefix.parts)] == prefix.parts:
            name = Path(*name.parts[len(prefix.parts) :])
        elif prefix.parts:
            continue
        suffix = name.suffix.lower()
        if suffix in WEIGHT_SUFFIXES:
            problems.append(f"tracked weight {relative}")
            continue
        if suffix in IMAGE_SUFFIXES and "reports/figures" not in relative.replace("\\", "/"):
            problems.append(f"tracked image {relative}")
            continue
        parts = {part.lower() for part in name.parts}
        if "data" in parts and name.name != ".gitkeep":
            problems.append(f"tracked data file {relative}")
            continue
        full = repo_root / relative
        try:
            if full.stat().st_size > MAX_FILE_BYTES:
                problems.append(f"tracked file over 5 MB {relative}")
        except OSError:
            continue

    if problems:
        detail = f"{len(problems)} hygiene problem(s): " + "; ".join(problems[:4])
        return 0.0, detail
    return 5.0, f"{len(files)} tracked files; no data, weights or large files"


def check_responsible(project: Path) -> CheckResult:
    """Check the model card sections, specific limits and repository hygiene."""
    text = read_text(project / "reports" / "model_card.md")
    half = WEIGHTS["responsible"] / 2.0
    earned = 0.0
    notes: list[str] = []

    if not text:
        notes.append("model card missing")
    elif "TODO" in text.upper():
        notes.append("model card still contains TODO")
    else:
        lower = text.lower()
        required = [
            "intended use",
            "out-of-scope",
            "limitations",
            "ethical",
            "human oversight",
            "maintenance",
        ]
        present = sum(1 for name in required if name in lower)
        limitations = _section(text, "limitations")
        bullets = len(re.findall(r"(?m)^\s*[-*]\s+", limitations))
        specific = bullets >= 3 and bool(
            re.search(r"\d|%|untested|measured|failure", limitations, re.I)
        )
        share = (present / len(required)) * 0.7 + (0.3 if specific else 0.0)
        earned += half * min(1.0, share)
        if present < len(required):
            notes.append(f"{present}/{len(required)} model-card sections")
        if not specific:
            notes.append("limitations need 3+ specific bullets")

    hygiene, hygiene_note = _hygiene(project)
    earned += hygiene
    if hygiene < half:
        notes.append(hygiene_note)

    detail = "model card and hygiene pass" if not notes else "; ".join(notes)
    if hygiene >= half and not notes:
        detail = "model card complete; " + hygiene_note
    return CheckResult("Model card and hygiene", WEIGHTS["responsible"], earned, detail)


def grade(project: Path, run_tests: bool) -> list[CheckResult]:
    """Run every check and return the results in rubric order."""
    return [
        check_files(project),
        check_readme(project),
        check_tests(project, run_tests=run_tests),
        check_metadata(project),
        check_report(project),
        check_responsible(project),
    ]


def print_table(results: list[CheckResult]) -> float:
    """Print the score table and return the total."""
    print("")
    print(f"{'Criterion':26s} {'Weight':>6s} {'Score':>6s}  {'Status':6s} Detail")
    print("-" * 104)
    total = 0.0
    total_weight = 0.0
    for result in results:
        total += result.earned
        total_weight += result.weight
        status = "PASS" if result.passed else "FAIL"
        print(
            f"{result.name:26s} {result.weight:6.1f} {result.earned:6.1f}  "
            f"{status:6s} {result.detail}"
        )
    print("-" * 104)
    percent = 100.0 * total / total_weight if total_weight else 0.0
    print(f"{'TOTAL':26s} {total_weight:6.1f} {total:6.1f}  {percent:5.1f}%")
    print("")
    return percent


def main(argv: list[str] | None = None) -> int:
    """Score one project and return a process exit code."""
    parser = argparse.ArgumentParser(
        description="Score a capstone submission against the module rubric.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/verify_submission.py final_project\n"
            "  python scripts/verify_submission.py final_project --run-tests\n"
        ),
    )
    parser.add_argument(
        "project",
        nargs="?",
        default=None,
        help="Project folder (default: final_project).",
    )
    parser.add_argument(
        "--run-tests",
        action="store_true",
        help="Run pytest instead of the static test-file check (slower, still no downloads).",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=70.0,
        help="Exit with status 1 below this percentage (default: 70).",
    )
    args = parser.parse_args(argv)

    if args.project:
        project = Path(args.project)
        if not project.is_absolute():
            candidate = (Path.cwd() / project).resolve()
            fallback = (MODULE_ROOT / project).resolve()
            project = candidate if candidate.exists() else fallback
    else:
        project = (MODULE_ROOT / "final_project").resolve()

    if not project.exists() or not project.is_dir():
        print(f"ERROR: project folder not found: {project}", file=sys.stderr)
        return 2

    print(f"Project: {project}")
    print(f"Mode   : {'pytest' if args.run_tests else 'static checks (no training)'}")
    results = grade(project, run_tests=args.run_tests)
    score = print_table(results)

    if score < args.min_score:
        print(f"RESULT: FAIL ({score:.1f}% < {args.min_score:.1f}% threshold)")
        return 1
    print(f"RESULT: PASS ({score:.1f}% >= {args.min_score:.1f}% threshold)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
