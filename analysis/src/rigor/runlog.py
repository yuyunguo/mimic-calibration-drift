"""Reproducibility record written next to every run's outputs."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import xgboost

from . import config
from .config import ANALYSIS_ROOT
from .task import Task


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ANALYSIS_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def data_hash(task: Task) -> str:
    """Hash of the rows (admission ids, outcomes, features) the analysis actually used."""
    h = hashlib.sha256()
    for df in [task.dev, *task.eras.values()]:
        cols = ["hadm_id", task.y_col, *task.cols] if "hadm_id" in df else [task.y_col, *task.cols]
        h.update(pd.util.hash_pandas_object(df[cols], index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


def _lock_hash() -> str:
    lock = ANALYSIS_ROOT / "uv.lock"
    return hashlib.sha256(lock.read_bytes()).hexdigest()[:16] if lock.exists() else "absent"


def write_run_metadata(run_dir: Path, task: Task, extra: dict[str, Any] | None = None) -> Path:
    """Write ``run_metadata.json`` (config, versions, git state, data hash)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "written": datetime.now().astimezone().isoformat(timespec="seconds"),
        "task": task.name,
        "predictors": list(task.cols),
        "outcome": task.y_col,
        "n_dev": len(task.dev),
        "n_eras": {e: len(d) for e, d in task.eras.items()},
        "data_hash": data_hash(task),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_rigor": bool(_git("status", "--porcelain", "--", "src/rigor")),
        "preregistration_commit": "367af63",
        "uv_lock_sha256": _lock_hash(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "statsmodels": statsmodels.__version__,
                     "xgboost": xgboost.__version__},
        "splits": dataclasses.asdict(config.SPLITS),
        "bootstrap": dataclasses.asdict(config.BOOT),
        "features": {k: v for k, v in dataclasses.asdict(config.FEATURES).items()
                     if k != "clip_ranges"},
        "clip_ranges": config.FEATURES.clip_ranges,
        "grids": {k: [{a: str(b) for a, b in g.items()} for g in v]
                  for k, v in config.model_grids().items()},
        "gb_max_rounds": config.GB_MAX_ROUNDS,
        **(extra or {}),
    }
    path = run_dir / "run_metadata.json"
    path.write_text(json.dumps(meta, indent=2, default=str))
    return path
