"""S13 (Addendum A1.2): Layer-1 sensitivity of the F2 conclusions to value handling.

Variants: S13_0 (rerun of the primary through the same code; its difference from the stored
primary is logged as a provenance check), S13a (no clipping), S13b (percentile clipping fitted on
the training partition), S13c (out-of-bounds values set to missing). The hyperparameters selected
for S13_0 are pinned for every variant, so a variant changes only the value handling. Statuses of
each variant are compared with S13_0: v1-gap exclusion, CITL margin pass, sign of an estimate
whose interval excludes zero.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pickle
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from .cohort_mimic import build_mimic_frame
from .config import ANCHORS, BOOT, ERAS, FEATURES, PLAN_PATH
from .equivalence import certified_bound
from .evaluate import contrast_draws, layer1_draw_table
from .governance import assert_addendum_registered, code_provenance
from .influence import central
from .layer1 import run_layer1
from .metrics import calibration_in_the_large, calibration_slope
from .plausibility import apply_variant, percentile_bounds, unbounded_clip
from .splits import layer1_split
from .task import Task, build_task
from .tuning import Tuned

logger = logging.getLogger(__name__)

ARCHS = ("RF", "LR", "GB")
STATS = {"slope": calibration_slope, "citl": calibration_in_the_large}


def cell_status(metric: str, contrast: str, d: np.ndarray) -> dict[str, Optional[bool]]:
    lo, hi = central(d, 0.95)
    _, _, m_star, _ = certified_bound(d)
    return {
        "v1_excluded": bool(hi < ANCHORS.v1_absolute_gap) if metric == "slope" and
        contrast.startswith("A:") else None,
        "citl_pass": bool(m_star <= ANCHORS.citl_margin) if metric == "citl" else None,
        "sign_excluded": bool(lo > 0 or hi < 0),
    }


def layer1_cells(metric: str, cd: Mapping[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    rows = []
    for (contrast, era), d in cd.items():
        lo, hi = central(d, 0.95)
        rows.append({"metric": metric, "contrast": contrast, "era": era,
                     "estimate": float(np.mean(d)), "lo95": lo, "hi95": hi,
                     **cell_status(metric, contrast, d)})
    return pd.DataFrame(rows)


def _lab(x: object) -> str:
    return "NA" if x is None or x != x else str(x)


def compare_to_primary(prim: pd.DataFrame, var: pd.DataFrame) -> pd.DataFrame:
    keys = ["metric", "contrast", "era"]
    m = prim.merge(var, on=keys, suffixes=("_p", "_v"))
    flips = np.zeros(len(m), dtype=bool)
    for c in ("v1_excluded", "citl_pass", "sign_excluded"):
        flips |= (m[f"{c}_p"].map(_lab) != m[f"{c}_v"].map(_lab)).to_numpy()
    m["changed"] = flips
    m["sign_flip"] = np.sign(m.estimate_p) != np.sign(m.estimate_v)
    return m


def _cells_for(l1: object, pairs=ANCHORS.pairs, eras=ERAS.prospective) -> pd.DataFrame:  # type: ignore[no-untyped-def]
    frames = []
    for metric, stat in STATS.items():
        dt = layer1_draw_table(l1.sets, l1.preds, ARCHS, list(eras), n_boot=BOOT.layer1, stat=stat)  # type: ignore[attr-defined]
        frames.append(layer1_cells(metric, contrast_draws(dt, pairs, eras)))
    return pd.concat(frames, ignore_index=True)


def _variant_task(task: Task, variant: str) -> Task:
    if variant in ("S13_0", "S13a"):
        return task
    clip = FEATURES.clip_ranges
    pct: dict[str, tuple[float, float]] = {}
    if variant == "S13b":
        split = layer1_split(task.y_dev, task.groups_dev, grouped=True)
        pct = percentile_bounds(task.dev.iloc[split.train], list(clip))
    dev = apply_variant(task.dev, variant, clip, pct)
    eras = {k: apply_variant(v, variant, clip, pct) for k, v in task.eras.items()}
    return dataclasses.replace(task, dev=dev, eras=eras)


def fixed_grids(tuned: Mapping[str, Tuned]) -> dict[str, list[dict]]:
    """Single-configuration grids pinning the baseline's selected hyperparameters (and boosting
    rounds), so a variant changes only the value handling and never re-tunes."""
    return {a: [{**t.params, **({"n_estimators": t.rounds} if t.rounds else {})}]
            for a, t in tuned.items()}


def run_s13(run_dir: Path, out_dir: Path, plan_path: Path = PLAN_PATH, n_jobs: int = 10,
            frame: Optional[pd.DataFrame] = None) -> None:
    commit = assert_addendum_registered(plan_path, "A1.2")
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = build_mimic_frame(FEATURES.lookback_days) if frame is None else frame
    task = build_task(frame, "CAL", "F2", "hospital_expire_flag", name="S13_F2")
    with open(run_dir / "layer1.pkl", "rb") as fh:
        stored = pickle.load(fh)
    prim = _cells_for(stored)
    prim.insert(0, "variant", "primary")
    all_cells, cmp_frames, repro = [prim], [], {}
    base, pinned = None, None
    for variant in ("S13_0", "S13a", "S13b", "S13c"):
        with unbounded_clip() if variant == "S13a" else nullcontext():
            l1 = run_layer1(_variant_task(task, variant), grids=pinned, n_jobs=n_jobs)
        if variant == "S13_0":
            pinned = fixed_grids(l1.tuned)
            repro = {a: float(max(np.max(np.abs(l1.preds[a][n] - stored.preds[a][n]))
                                  for n in stored.preds[a])) for a in ARCHS}
            logger.info("S13_0 max |dp| vs stored: %s", repro)
        cells = _cells_for(l1)
        cells.insert(0, "variant", variant)
        all_cells.append(cells)
        if variant == "S13_0":
            base = cells.drop(columns="variant")   # baseline: same code and data as the variants
        # S13_0 is compared with the stored primary (provenance); variants with S13_0
        ref = prim.drop(columns="variant") if variant == "S13_0" else base
        c = compare_to_primary(ref, cells.drop(columns="variant"))
        c.insert(0, "variant", variant)
        cmp_frames.append(c)
        pd.concat(all_cells).to_csv(out_dir / "s13_contrasts.csv", index=False)
        pd.concat(cmp_frames).to_csv(out_dir / "s13_comparison.csv", index=False)
    (out_dir / "s13_manifest.json").write_text(json.dumps(
        {"addendum": "A1.2", "registration_commit": commit, **code_provenance(),
         "rerun_max_abs_diff": repro, "pinned_configs": pinned,
         "changed_cells": {v: int(f.changed.sum()) for v, f in
                           zip(("S13_0", "S13a", "S13b", "S13c"), cmp_frames)}}, indent=2))
