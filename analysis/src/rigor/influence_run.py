"""Runner for the fit-level influence analysis of Addendum A1.2 (no refitting, no exclusion)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .addendum import ARCHS, EICU_TEST_ERA, _load, _sha
from .config import ANCHORS, BOOT, ERAS, PLAN_PATH
from .evaluate import draw_table
from .governance import assert_addendum_registered, code_provenance
from .influence import FLAG_Z, SEED, cell_summary, modified_z, per_fit_draws, per_fit_values
from .metrics import calibration_in_the_large, calibration_slope

logger = logging.getLogger(__name__)

STATS = {"slope": calibration_slope, "citl": calibration_in_the_large}
_OFFSET = {("MIMIC", "F1"): 0, ("MIMIC", "F2"): 24, ("eICU", "F1"): 48, ("eICU", "F2"): 60}


def _eras(db: str) -> tuple[str, ...]:
    return ERAS.prospective if db == "MIMIC" else (EICU_TEST_ERA,)


def draw_eras(db: str) -> tuple[str, ...]:
    """Eras resampled in ``draw_table``: all four for MIMIC, so T1 reproduces the registered stream."""
    return ERAS.tests if db == "MIMIC" else (EICU_TEST_ERA,)


def cell_keys(db: str) -> list[tuple[str, str, str, str]]:
    """(metric, pair, estimand, era) in the protocol order, per database and feature set."""
    return [(m, f"{a}-{b}", est, era) for m in STATS for a, b in ANCHORS.pairs
            for est in ("A", "D") for era in _eras(db)]


def global_index(db: str, fs: str, metric: str, pair: str, estimand: str, era: str) -> int:
    return _OFFSET[(db, fs)] + cell_keys(db).index((metric, pair, estimand, era))


def changed_columns(old: pd.DataFrame, new: pd.DataFrame, tol: float = 1e-12) -> list[str]:
    """Columns of ``old`` that differ in ``new`` (absent, or values beyond ``tol``); columns only
    in ``new`` are ignored. ``["<row count>"]`` if the tables differ in length."""
    if len(old) != len(new):
        return ["<row count>"]
    bad = []
    for col in old.columns:
        if col not in new.columns:
            bad.append(col)
        elif pd.api.types.is_numeric_dtype(old[col]):
            if not np.allclose(old[col], new[col], atol=tol, rtol=0, equal_nan=True):
                bad.append(col)
        elif not old[col].fillna("").astype(str).equals(new[col].fillna("").astype(str)):
            bad.append(col)
    return bad


def run_influence(db: str, fs: str, run_dir: Path, out_dir: Path, plan_path: Path = PLAN_PATH,
                  n_boot: int = BOOT.per_fit) -> None:
    commit = assert_addendum_registered(plan_path, "A1.2")
    eras = draw_eras(db)
    fits, common = _load(run_dir, ("internal_test", *eras))
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = np.array([f.repeat for f in fits])
    sel = pd.read_csv(run_dir / "layer2_selected.csv")
    cells, per_fit, flagged = [], [], []
    for metric, stat in STATS.items():
        draws = draw_table(fits, common, ARCHS, stat, n_boot, eras=eras)
        for m, pair, est, era in cell_keys(db):
            if m != metric:
                continue
            a, b = pair.split("-")
            c = per_fit_values(fits, common, stat, a, b, era, est)
            d = per_fit_draws(draws, a, b, era, est)
            gi = global_index(db, fs, m, pair, est, era)
            s = cell_summary(c, d, blocks, SEED + gi)
            ident = {"database": db, "featureset": fs, "metric": m, "pair": pair,
                     "estimand": est, "era": era, "cell_index": gi}
            cells.append({**ident, **{k: v for k, v in s.items() if k != "flagged_fits"},
                          "flagged_fits": ";".join(f"r{fits[j].repeat}k{fits[j].fold}"
                                                   for j in s["flagged_fits"])})  # type: ignore[attr-defined]
            z = modified_z(c)
            for j, f in enumerate(fits):
                per_fit.append({**ident, "repeat": f.repeat, "fold": f.fold,
                                "c": float(c[j]), "z": float(z[j]), "flag": bool(abs(z[j]) > FLAG_Z)})
                if abs(z[j]) > FLAG_Z:
                    row = sel[(sel.repeat == f.repeat) & (sel.fold == f.fold)]
                    cfg = {r.arch: r.params for r in row.itertuples()}
                    share = {f"share_{ar}": float((sel[sel.arch == ar].params == cfg[ar]).mean())
                             for ar in cfg}
                    flagged.append({**ident, "repeat": f.repeat, "fold": f.fold, "c": float(c[j]),
                                    "z": float(z[j]), **{f"cfg_{k}": v for k, v in cfg.items()},
                                    **share})
    pd.DataFrame(cells).to_csv(out_dir / "influence_cells.csv", index=False)
    pd.DataFrame(per_fit).to_csv(out_dir / "fit_contrasts.csv", index=False)
    pd.DataFrame(flagged).to_csv(out_dir / "flagged_fits.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps({
        "addendum": "A1.2", "database": db, "featureset": fs, "registration_commit": commit,
        **code_provenance(), "created": datetime.now(timezone.utc).isoformat(), "n_fits": len(fits), "n_boot": n_boot,
        "n_cells": len(cells), "n_flagged_pairs": len(flagged),
        "distinct_flagged_fits": sorted({f"r{r['repeat']}k{r['fold']}" for r in flagged}),
        "inputs": {p.name: _sha(p) for p in sorted((run_dir / "fits").glob("fit_r*_k*.pkl"))},
    }, indent=2))
    logger.info("%s %s: %d cells, %d flagged (cell, fit) pairs", db, fs, len(cells), len(flagged))
