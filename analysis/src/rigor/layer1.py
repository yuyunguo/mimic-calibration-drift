"""Layer 1: tune on a fixed validation set, refit on train, evaluate once (Section 6.1)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .calibration import METHODS, calibrate_sets
from .config import ARCHS, SPLITS
from .pipelines import make_estimator
from .splits import DevSplit, assert_group_disjoint, layer1_split
from .task import Task
from .tuning import Tuned, tune

logger = logging.getLogger(__name__)

SEEDED = ("RF", "GB", "XGB")


@dataclass
class SetData:
    """Outcome and patient ids for one evaluation set."""

    y: np.ndarray
    groups: np.ndarray


@dataclass
class Layer1Result:
    split: DevSplit
    tuned: dict[str, Tuned]
    sets: dict[str, SetData]
    preds: dict[str, dict[str, np.ndarray]]          # arch -> set -> p (seed 42)
    seed_preds: dict[str, dict[int, dict[str, np.ndarray]]] = field(default_factory=dict)
    cal: dict[str, dict[str, dict[str, np.ndarray]]] = field(default_factory=dict)  # method->arch->set->p


def evaluation_sets(task: Task, split: DevSplit) -> dict[str, pd.DataFrame]:
    """Named evaluation frames: train, validation, internal test, and each temporal era."""
    sets = {
        "train": task.dev.iloc[split.train],
        "val": task.dev.iloc[split.val],
        "internal_test": task.dev.iloc[split.test],
    }
    sets.update(task.eras)
    return sets


def fit_predict(
    arch: str, tuned: Tuned, cols: Sequence[str], train: pd.DataFrame, y_col: str, seed: int,
    sets: dict[str, pd.DataFrame], n_jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Refit the tuned configuration on ``train`` and predict every named set."""
    model = make_estimator(arch, tuned.final_params(), cols, seed, n_jobs)
    model.fit(train, train[y_col].to_numpy().astype(int))
    return {name: model.predict_proba(df)[:, 1] for name, df in sets.items()}


def run_layer1(
    task: Task,
    archs: Sequence[str] = ARCHS,
    seeds: Sequence[int] = SPLITS.algo_seeds,
    grids: Optional[dict[str, list[dict[str, Any]]]] = None,
    n_jobs: int = 1,
    grouped_split: bool = True,
) -> Layer1Result:
    """Run the primary fixed-split analysis for ``task``."""
    split = layer1_split(task.y_dev, task.groups_dev, grouped=grouped_split)
    if grouped_split:
        assert_group_disjoint(task.groups_dev, split.train, split.val, split.test)
    sets_df = evaluation_sets(task, split)
    sets = {n: SetData(d[task.y_col].to_numpy().astype(int), d["subject_id"].to_numpy())
            for n, d in sets_df.items()}
    train = task.dev.iloc[split.train]
    folds = [(split.train, split.val)]
    tuned: dict[str, Tuned] = {}
    preds: dict[str, dict[str, np.ndarray]] = {}
    seed_preds: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    cal: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for arch in archs:
        grid = grids.get(arch) if grids else None
        tuned[arch] = tune(arch, task.dev, task.y_dev, folds, task.cols, SPLITS.seed, grid=grid)
        arch_seeds = seeds if arch in SEEDED else (SPLITS.seed,)
        seed_preds[arch] = {}
        for s in arch_seeds:
            seed_preds[arch][s] = fit_predict(arch, tuned[arch], task.cols, train, task.y_col, s,
                                              sets_df, n_jobs)
        preds[arch] = seed_preds[arch][SPLITS.seed]
        for m, by_set in calibrate_sets(METHODS, preds[arch]["val"], sets["val"].y,
                                        preds[arch]).items():
            cal.setdefault(m, {})[arch] = by_set
        logger.info("layer1 %s done (%d seeds)", arch, len(arch_seeds))
    return Layer1Result(split, tuned, sets, preds, seed_preds, cal)
