"""Experiment runs: one unique folder per run, the same layout everywhere.

Every lab (CLI or notebook) writes a run like this::

    outputs/<lab>/experiment_20261214_161616[_tag]/
        config.json      resolved configuration + environment (GPU, torch, git)
        metrics.json     final metrics (merged on every save)
        training.log     timestamped progress lines
        model.pth        optional state_dict checkpoint
        figures/         PNG figures
    outputs/<lab>/latest.txt   name of the newest run folder

Folders are never reused, so runs cannot overwrite each other. ``list_runs``
and ``runs_table`` load earlier runs back for comparison in a notebook.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from labkit.io import git_commit, save_json, utc_timestamp

RUN_PREFIX = "experiment_"
LATEST_FILE = "latest.txt"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def _to_jsonable(config: Any) -> dict[str, Any]:
    """Turn a dataclass or mapping into a plain dictionary."""
    if config is None:
        return {}
    if is_dataclass(config) and not isinstance(config, type):
        return asdict(config)
    if isinstance(config, dict):
        return dict(config)
    raise TypeError(f"config must be a dataclass or dict, got {type(config).__name__}")


def _unique_run_dir(lab_dir: Path, tag: str | None) -> Path:
    """Create and return a new, never-before-used run folder."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{RUN_PREFIX}{stamp}" + (f"_{tag}" if tag else "")
    lab_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(1000):
        candidate = lab_dir / (base if attempt == 0 else f"{base}_{attempt:02d}")
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(f"could not create a unique run folder under {lab_dir}")


class ExperimentRun:
    """A single experiment folder with config, metrics, log and figures.

    Use :meth:`create` for a new timestamped run, or :meth:`at` to write into an
    explicit folder (kept for ``--out DIR`` backwards compatibility).

    Example::

        run = ExperimentRun.create(OUTPUTS / "lab_2_1", config=cfg, tag="smoke")
        run.log("training started")
        run.save_metrics({"val_accuracy": 0.81})
        fig_path = run.figure_path("loss.png")
        run.close()
    """

    def __init__(self, path: Path, *, console: bool = True, is_new_run: bool = False) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.figures_dir = self.path / "figures"
        self._is_new_run = is_new_run
        self._metrics: dict[str, Any] = {}
        self._logger = logging.getLogger(f"labkit.run.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._file_handler = logging.FileHandler(self.path / "training.log", encoding="utf-8")
        self._file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
        self._logger.addHandler(self._file_handler)
        if console:
            stream = logging.StreamHandler(sys.stdout)
            stream.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(stream)

    # ------------------------------------------------------------------ factories
    @classmethod
    def create(
        cls,
        lab_dir: str | Path,
        *,
        config: Any = None,
        tag: str | None = None,
        console: bool = True,
    ) -> ExperimentRun:
        """Create ``<lab_dir>/experiment_<timestamp>[_tag]`` and save the config.

        Args:
            lab_dir: Folder that collects all runs of one lab.
            config: Dataclass or mapping saved to ``config.json``.
            tag: Optional short suffix such as ``"smoke"`` or ``"notebook"``.
            console: Also print log lines to stdout.

        Returns:
            The new run.
        """
        run = cls(_unique_run_dir(Path(lab_dir), tag), console=console, is_new_run=True)
        run.save_config(config)
        return run

    @classmethod
    def at(cls, path: str | Path, *, config: Any = None, console: bool = True) -> ExperimentRun:
        """Open (or create) an explicit run folder and save the config."""
        run = cls(Path(path), console=console)
        run.save_config(config)
        return run

    # ------------------------------------------------------------------ writing
    def save_config(self, config: Any) -> Path:
        """Write ``config.json`` with the configuration and environment facts."""
        from labkit.device import describe_hardware

        payload = {
            "config": _to_jsonable(config),
            "created_utc": utc_timestamp(),
            "git_commit": git_commit(),
            "environment": describe_hardware(),
        }
        return save_json(self.path / "config.json", payload)

    def save_metrics(self, metrics: dict[str, Any]) -> Path:
        """Merge ``metrics`` into ``metrics.json`` and rewrite it."""
        self._metrics.update(metrics)
        return save_json(self.path / "metrics.json", self._metrics)

    def log(self, message: str, *args: Any) -> None:
        """Write one progress line to ``training.log`` (and stdout if enabled)."""
        self._logger.info(message, *args)

    def figure_path(self, name: str) -> Path:
        """Return ``figures/<name>``, creating the folder."""
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        return self.figures_dir / name

    def file_path(self, name: str) -> Path:
        """Return a path for any other artifact inside the run folder."""
        return self.path / name

    def save_checkpoint(self, model: Any, name: str = "model.pth", **extra: Any) -> Path:
        """Save ``model.state_dict()`` plus optional metadata with ``torch.save``."""
        import torch

        destination = self.path / name
        torch.save({"state_dict": model.state_dict(), **extra}, destination)
        self.log("Saved checkpoint %s", destination.name)
        return destination

    def close(self) -> None:
        """Flush the log, detach handlers and update ``latest.txt``."""
        for handler in list(self._logger.handlers):
            handler.flush()
            if handler is self._file_handler:
                handler.close()
            self._logger.removeHandler(handler)
        if self._is_new_run:
            (self.path.parent / LATEST_FILE).write_text(self.path.name + "\n", encoding="utf-8")

    def __enter__(self) -> ExperimentRun:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"ExperimentRun({str(self.path)!r})"


# ---------------------------------------------------------------------- reading
def list_runs(lab_dir: str | Path) -> list[Path]:
    """Return every run folder under ``lab_dir``, oldest first."""
    folder = Path(lab_dir)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_dir() and p.name.startswith(RUN_PREFIX))


def latest_run(lab_dir: str | Path) -> Path | None:
    """Return the newest run folder, or ``None`` when there is none."""
    runs = list_runs(lab_dir)
    return runs[-1] if runs else None


def load_run(run_dir: str | Path) -> dict[str, Any]:
    """Load ``config.json`` and ``metrics.json`` of one run."""
    folder = Path(run_dir)
    result: dict[str, Any] = {"run": folder.name, "path": str(folder)}
    for name in ("config", "metrics"):
        file = folder / f"{name}.json"
        result[name] = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}
    return result


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, dict):
        for key, inner in value.items():
            _flatten(f"{prefix}{key}.", inner, out)
    elif not isinstance(value, list):
        out[prefix.rstrip(".")] = value


def runs_table(lab_dir: str | Path) -> list[dict[str, Any]]:
    """Return one flat row per run: run name, config values and scalar metrics.

    Pass the result to ``pandas.DataFrame`` to compare runs side by side.
    """
    rows = []
    for run_dir in list_runs(lab_dir):
        data = load_run(run_dir)
        row: dict[str, Any] = {"run": data["run"]}
        _flatten("", data["config"].get("config", {}), row)
        row["device"] = data["config"].get("environment", {}).get("device")
        metrics: dict[str, Any] = {}
        _flatten("", data["metrics"], metrics)
        row.update({f"metric.{key}": value for key, value in metrics.items()})
        rows.append(row)
    return rows
