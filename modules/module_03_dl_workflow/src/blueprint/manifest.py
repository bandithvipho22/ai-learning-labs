"""Hash run artefacts and write the reproducibility manifest.

``artifacts.json`` answers the question "which exact files produced this
result?". It stores the SHA-256 hash, size and modification time of every
artefact, plus the git commit, timestamp and the resolved configuration.
"""

from __future__ import annotations

import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from labkit.io import git_commit, utc_timestamp
from labkit.io import save_json as _save_json

logger = logging.getLogger(__name__)


def file_record(root: str | Path, path: str | Path) -> dict[str, Any]:
    """Describe one artefact relative to a run folder.

    Args:
        root: Run folder.
        path: File inside (or below) the run folder.

    Returns:
        Dictionary with relative path, bytes, sha256 and modified time.
    """
    from labkit import sha256_file

    base = Path(root)
    target = Path(path)
    relative = target.resolve().relative_to(base.resolve()).as_posix()
    stat = target.stat()
    return {
        "path": relative,
        "bytes": stat.st_size,
        "sha256": sha256_file(target),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }


def collect_artifacts(
    root: str | Path, exclude: tuple[str, ...] = ("artifacts.json",)
) -> list[dict]:
    """Hash every file below a run folder.

    Args:
        root: Run folder.
        exclude: File names to skip (the manifest itself must not hash itself).

    Returns:
        Sorted list of :func:`file_record` dictionaries.
    """
    base = Path(root)
    records: list[dict[str, Any]] = []
    for path in sorted(item for item in base.rglob("*") if item.is_file()):
        if path.name in exclude:
            continue
        records.append(file_record(base, path))
    return records


def build_manifest(
    run_dir: str | Path,
    *,
    config: dict[str, Any],
    stages: list[dict[str, Any]],
    metrics: dict[str, Any] | None = None,
    canvas_path: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the manifest dictionary without writing it.

    Args:
        run_dir: Run folder whose files are hashed.
        config: Resolved pipeline configuration.
        stages: Stage records with name, status, inputs and outputs.
        metrics: Final metrics.
        canvas_path: Optional canvas file to hash too.
        extra: Additional JSON-serialisable fields.

    Returns:
        Manifest with ``created_utc``, ``git_commit``, ``python``, ``platform``,
        ``config``, ``metrics``, ``stages`` and ``artifacts``.
    """
    manifest: dict[str, Any] = {
        "created_utc": utc_timestamp(),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config": config,
        "metrics": metrics or {},
        "stages": stages,
        "artifacts": collect_artifacts(run_dir),
    }
    if canvas_path is not None:
        from labkit import sha256_file

        manifest["canvas"] = {
            "path": str(canvas_path),
            "sha256": sha256_file(canvas_path),
        }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(run_dir: str | Path, manifest: dict[str, Any]) -> Path:
    """Write ``artifacts.json`` into the run folder.

    Args:
        run_dir: Run folder.
        manifest: Output of :func:`build_manifest`.

    Returns:
        Path of the written file.
    """
    path = Path(run_dir) / "artifacts.json"
    _save_json(path, manifest)
    logger.info("Wrote manifest with %d artefacts to %s", len(manifest["artifacts"]), path)
    return path


def verify_manifest(run_dir: str | Path, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Re-hash artefacts and compare them with a manifest.

    Args:
        run_dir: Run folder.
        manifest: Manifest to check; loaded from ``artifacts.json`` when omitted.

    Returns:
        Dictionary with ``ok``, ``missing`` and ``changed`` relative paths.
    """
    import json

    base = Path(run_dir)
    if manifest is None:
        with (base / "artifacts.json").open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)

    missing: list[str] = []
    changed: list[str] = []
    for record in manifest.get("artifacts", []):
        target = base / record["path"]
        if not target.exists():
            missing.append(record["path"])
            continue
        if file_record(base, target)["sha256"] != record["sha256"]:
            changed.append(record["path"])
    ok = not missing and not changed
    logger.info(
        "Manifest verification: ok=%s, %d missing, %d changed", ok, len(missing), len(changed)
    )
    return {"ok": ok, "missing": missing, "changed": changed}


__all__ = [
    "build_manifest",
    "collect_artifacts",
    "file_record",
    "verify_manifest",
    "write_manifest",
]
