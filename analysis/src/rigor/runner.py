"""Shared driver: Layer 1, Layer 2, evaluation tables, and contrasts for any :class:`Task`."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

from .config import ARCHS
from .evaluate import contrast_table, fit_point_table, point_table, slope_draw_table
from .layer1 import Layer1Result, run_layer1
from .layer2 import FitPreds, run_layer2
from .runlog import write_run_metadata
from .task import Task

logger = logging.getLogger(__name__)


def write_layer1(l1: Layer1Result, run_dir: Path) -> None:
    sets = l1.sets
    point_table(l1.preds, sets, "layer1").to_csv(run_dir / "layer1_metrics.csv", index=False)
    pd.DataFrame([{"arch": a, "params": str(t.params), "rounds": t.rounds,
                   "cv_logloss": t.cv_logloss} for a, t in l1.tuned.items()]
                 ).to_csv(run_dir / "layer1_selected.csv", index=False)
    pd.DataFrame([{"arch": t.arch, **row} for t in l1.tuned.values() for row in t.table]
                 ).to_csv(run_dir / "layer1_grid_table.csv", index=False)
    with open(run_dir / "layer1.pkl", "wb") as fh:
        pickle.dump(l1, fh)


def run_task(
    task: Task, run_dir: Path, n_jobs: int = 10, layer1_only: bool = False,
    archs: Sequence[str] = ARCHS, eras: Optional[Sequence[str]] = None,
    grids: Optional[dict[str, list[dict[str, Any]]]] = None,
    pairs: Sequence[tuple[str, str]] = (("RF", "GB"), ("RF", "LR")),
    grouped_split: bool = True,
) -> tuple[Layer1Result, list[FitPreds]]:
    """Run the pre-registered pipeline for ``task`` and write all tables to ``run_dir``."""
    if not grouped_split and not layer1_only:
        raise ValueError("grouped_split=False applies to Layer 1 only; pass layer1_only=True")
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(run_dir, task)
    eras = list(eras) if eras is not None else list(task.eras)
    l1 = run_layer1(task, archs, grids=grids, n_jobs=n_jobs, grouped_split=grouped_split)
    write_layer1(l1, run_dir)
    if layer1_only:
        return l1, []
    common = {n: l1.sets[n] for n in ("internal_test", *eras)}
    fits = run_layer2(task, l1.split, run_dir / "fits", archs, grids=grids, n_jobs=n_jobs)
    fit_point_table(fits, common).to_csv(run_dir / "layer2_fit_metrics.csv", index=False)
    pd.DataFrame([{"repeat": f.repeat, "fold": f.fold, "arch": a, **info}
                  for f in fits for a, info in f.tuned.items()]
                 ).to_csv(run_dir / "layer2_selected.csv", index=False)
    for method in (None, "platt", "iso"):
        tag = "" if method is None else f"_{method}"
        if method is not None:
            fit_point_table(fits, common, method).to_csv(
                run_dir / f"layer2_fit_metrics{tag}.csv", index=False)
        tab = contrast_table(slope_draw_table(fits, common, archs, method=method, eras=eras),
                             pairs=pairs, eras=eras)
        tab.to_csv(run_dir / f"layer2_contrasts{tag}.csv", index=False)
        logger.info("contrasts%s:\n%s", tag, tab.round(4).to_string())
    return l1, fits
