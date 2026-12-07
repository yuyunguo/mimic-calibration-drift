"""Layer 2: repeated nested grouped CV for split robustness (Section 6.2).

Each of the 25 outer fits tunes on inner folds of its own training rows, refits, and predicts the
outer held-out fold, the locked internal test set, and every temporal era. Fits are independent,
run in parallel, and are written to disk one by one so an interrupted run can resume.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .calibration import METHODS, calibrate_sets
from .config import ARCHS, SPLITS
from .pipelines import make_estimator
from .splits import DevSplit, inner_folds, outer_folds
from .task import Task
from .tuning import tune

logger = logging.getLogger(__name__)


@dataclass
class FitPreds:
    """Predictions of one outer fit for every architecture and evaluation set."""

    repeat: int
    fold: int
    tuned: dict[str, dict[str, Any]]
    preds: dict[str, dict[str, np.ndarray]]      # arch -> set -> p
    y: dict[str, np.ndarray]                      # fit-specific sets: train, heldout
    groups: dict[str, np.ndarray]
    cal: dict[str, dict[str, dict[str, np.ndarray]]] = field(default_factory=dict)  # method->arch->set->p


def _fit_path(run_dir: Path, r: int, k: int) -> Path:
    return run_dir / f"fit_r{r}_k{k}.pkl"


def _one_fit(
    task: Task, split: DevSplit, r: int, k: int, tr: np.ndarray, te: np.ndarray,
    archs: Sequence[str], grids: Optional[dict[str, list[dict[str, Any]]]], run_dir: Path,
) -> FitPreds:
    path = _fit_path(run_dir, r, k)
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    tv = task.dev.iloc[split.train_val].reset_index(drop=True)
    train, held = tv.iloc[tr].reset_index(drop=True), tv.iloc[te].reset_index(drop=True)
    y_tr = train[task.y_col].to_numpy().astype(int)
    inner = inner_folds(y_tr, train["subject_id"].to_numpy(), SPLITS.seed + 100 * r + k)
    sets: dict[str, pd.DataFrame] = {
        "train": train, "heldout": held, "internal_test": task.dev.iloc[split.test],
        **task.eras,
    }
    tuned_info: dict[str, dict[str, Any]] = {}
    preds: dict[str, dict[str, np.ndarray]] = {}
    cal: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for arch in archs:
        t = tune(arch, train, y_tr, inner, task.cols, SPLITS.seed,
                 grid=grids.get(arch) if grids else None)
        model = make_estimator(arch, t.final_params(), task.cols, SPLITS.seed)
        model.fit(train, y_tr)
        preds[arch] = {n: model.predict_proba(d)[:, 1] for n, d in sets.items()}
        tuned_info[arch] = {"params": dict(t.params), "rounds": t.rounds,
                            "cv_logloss": t.cv_logloss}
        oof = np.empty(len(train))
        for tr_i, va_i in inner:
            m_i = make_estimator(arch, t.final_params(), task.cols, SPLITS.seed)
            m_i.fit(train.iloc[tr_i], y_tr[tr_i])
            oof[va_i] = m_i.predict_proba(train.iloc[va_i])[:, 1]
        for meth, by_set in calibrate_sets(METHODS, oof, y_tr, preds[arch]).items():
            cal.setdefault(meth, {})[arch] = by_set
    fp = FitPreds(
        r, k, tuned_info, preds,
        {"train": y_tr, "heldout": held[task.y_col].to_numpy().astype(int)},
        {"train": train["subject_id"].to_numpy(), "heldout": held["subject_id"].to_numpy()},
        cal,
    )
    with open(path, "wb") as fh:
        pickle.dump(fp, fh)
    logger.info("layer2 fit r=%d k=%d done", r, k)
    return fp


def run_layer2(
    task: Task,
    split: DevSplit,
    run_dir: Path,
    archs: Sequence[str] = ARCHS,
    grids: Optional[dict[str, list[dict[str, Any]]]] = None,
    n_jobs: int = 10,
) -> list[FitPreds]:
    """Run (or resume) all 25 outer fits; returns them in (repeat, fold) order."""
    run_dir.mkdir(parents=True, exist_ok=True)
    tv = task.dev.iloc[split.train_val].reset_index(drop=True)
    y_tv = tv[task.y_col].to_numpy().astype(int)
    g_tv = tv["subject_id"].to_numpy()
    jobs = list(outer_folds(y_tv, g_tv))
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_one_fit)(task, split, r, k, tr, te, archs, grids, run_dir)
        for r, k, tr, te in jobs)
    return sorted(out, key=lambda f: (f.repeat, f.fold))
