"""Defect factorial for Addendum A1: re-introduce v1 design defects one subset at a time.

Four binary factors (tuning, leak, era, split) give 2^4 cells. Four cells already exist from
pre-registered runs (none = primary, S2, S4, S5) and are reused; twelve are new, per feature
set (F1 registered; F2 added by amendment A1.1). All cells are Layer 1 only. The ``split`` factor is a patient-ungrouped Layer-1 split, not v1's exact
80/20 design.
"""

from __future__ import annotations

import logging
import pickle
from itertools import combinations, permutations
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .bootstrap import percentile_ci
from .config import BOOT, ERAS, OUTPUT_ROOT, PLAN_PATH
from .evaluate import contrast_draws, layer1_draw_table
from .governance import assert_addendum_registered
from .layer1 import Layer1Result
from .sensitivity import SPECS, Spec

logger = logging.getLogger(__name__)

FACTORS: tuple[str, ...] = ("tuning", "leak", "era", "split")

_EXISTING: dict[frozenset[str], str] = {  # {} formats with the feature set
    frozenset(): "CAL_{fs}_hospital_expire_flag",
    frozenset({"leak"}): "sensitivity/S2_CAL_{fs}_hospital_expire_flag",
    frozenset({"tuning"}): "sensitivity/S4_CAL_{fs}_hospital_expire_flag",
    frozenset({"era"}): "sensitivity/S5_AYG_{fs}_hospital_expire_flag",
}


def all_cells() -> list[frozenset[str]]:
    """All 16 subsets of the four factors, ordered by size then factor order."""
    return [frozenset(c) for k in range(len(FACTORS) + 1) for c in combinations(FACTORS, k)]


def cell_id(cell: frozenset[str]) -> str:
    """Stable identifier, for example ``FX_tuning+era``; the empty set is ``FX_none``."""
    return "FX_" + ("+".join(sorted(cell, key=FACTORS.index)) or "none")


def cell_spec(cell: frozenset[str]) -> Spec:
    """Run specification for one cell (primary outcome, Layer 1 only)."""
    unknown = cell - set(FACTORS)
    if unknown:
        raise ValueError(f"Unknown factors: {sorted(unknown)}")
    return Spec(
        cell_id(cell), f"Factorial cell with defects: {sorted(cell) or 'none'}",
        featuresets=("F1", "F2"), design="AYG" if "era" in cell else "CAL",
        extra_cols=("n_diagnoses_all",) if "leak" in cell else (),
        grids=SPECS["S4"].grids if "tuning" in cell else None,
        grouped_split="split" not in cell,
    )


def cell_dir(cell: frozenset[str], root: Path = OUTPUT_ROOT, featureset: str = "F1") -> Path:
    """Output directory of a cell: pre-registered run for the four reused cells, else new
    (``factorial/FX_*`` for F1, ``factorial/F2/FX_*`` for F2)."""
    if featureset not in ("F1", "F2"):
        raise ValueError(f"Unknown feature set: {featureset}")
    rel = _EXISTING.get(cell)
    if rel:
        return root / rel.format(fs=featureset)
    sub = Path("factorial") if featureset == "F1" else Path("factorial") / featureset
    return root / sub / cell_id(cell)


# v1 pipeline RF-GB values (plan Section 2): absolute gap and published-point drift gap.
V1_REFERENCE: dict[tuple[str, str], float] = {
    ("A", "2017 - 2019"): 0.191, ("A", "2020 - 2022"): 0.187,
    ("D", "2017 - 2019"): 0.011, ("D", "2020 - 2022"): 0.008,
}


def shapley(values: Mapping[frozenset[str], float]) -> dict[str, float]:
    """Exact Shapley attribution of ``v(all) - v(none)`` over the four defect factors.

    Averages each factor's marginal contribution over all orderings. ``KeyError`` if any of
    the sixteen cells is missing.
    """
    missing = [c for c in all_cells() if c not in values]
    if missing:
        raise KeyError(f"Missing factorial cells: {[cell_id(c) for c in missing]}")
    phi = dict.fromkeys(FACTORS, 0.0)
    orders = list(permutations(FACTORS))
    for order in orders:
        seen: frozenset[str] = frozenset()
        for f in order:
            phi[f] += values[seen | {f}] - values[seen]
            seen = seen | {f}
    return {f: v / len(orders) for f, v in phi.items()}


def cell_draws(l1: Layer1Result, n_boot: int = BOOT.layer1) -> dict[tuple[str, str], np.ndarray]:
    """Bootstrap draws of the RF-GB absolute (A) and drift (D) slope contrasts, per era."""
    eras = ERAS.prospective
    draws = layer1_draw_table(l1.sets, l1.preds, ("RF", "GB"), eras, n_boot)
    cd = contrast_draws(draws, (("RF", "GB"),), eras)
    return {(label[0], era): d for (label, era), d in cd.items()}


def cell_values(l1: Layer1Result, n_boot: int = BOOT.layer1) -> dict[tuple[str, str], float]:
    """Point estimates (bootstrap means) keyed ``(estimand, era)``."""
    return {k: float(np.mean(d)) for k, d in cell_draws(l1, n_boot).items()}


def summarize_factorial(
    featureset: str, out_dir: Path, root: Path = OUTPUT_ROOT, plan_path: Path = PLAN_PATH,
    n_boot: int = BOOT.layer1,
) -> dict[str, pd.DataFrame]:
    """Cell table, Shapley attribution, ranking stability and v1 comparison for one feature set."""
    assert_addendum_registered(plan_path, "A1.1" if featureset == "F2" else "A1")
    rows = []
    for cell in all_cells():
        path = cell_dir(cell, root, featureset) / "layer1.pkl"
        if not path.exists():
            raise FileNotFoundError(path)
        with open(path, "rb") as fh:
            l1 = pickle.load(fh)
        for (est, era), d in cell_draws(l1, n_boot).items():
            lo, hi = percentile_ci(d, BOOT.alpha)
            rows.append({"featureset": featureset, "cell": cell_id(cell),
                         "factors": "+".join(sorted(cell, key=FACTORS.index)) or "none",
                         "estimand": est, "era": era, "estimate": float(np.mean(d)),
                         "ci_low": lo, "ci_high": hi})
    cells = pd.DataFrame(rows)
    by_id = {cell_id(c): c for c in all_cells()}
    cells["_cell"] = cells["cell"].map(by_id)

    sh_rows, phi_by_col = [], {}
    for (est, era), g in cells.groupby(["estimand", "era"], sort=False):
        values = dict(zip(g["_cell"], g["estimate"]))
        phi = shapley(values)
        total = values[frozenset(FACTORS)] - values[frozenset()]
        phi_by_col[(est, era)] = phi
        sh_rows += [{"featureset": featureset, "estimand": est, "era": era, "factor": f,
                     "shapley": v, "total_effect": total} for f, v in phi.items()]
    shap = pd.DataFrame(sh_rows)

    cols = list(phi_by_col)
    stab = []
    for c in cols:
        a = [abs(phi_by_col[c][f]) for f in FACTORS]
        rhos = [spearmanr(a, [abs(phi_by_col[o][f]) for f in FACTORS])[0] for o in cols if o != c]
        order = sorted(FACTORS, key=lambda f: -abs(phi_by_col[c][f]))
        stab.append({"featureset": featureset, "estimand": c[0], "era": c[1],
                     "top_factor": order[0], "rank_order": ">".join(order),
                     "spearman": float(np.nanmean(rhos))})
    stability = pd.DataFrame(stab)

    full = cells[cells["cell"] == cell_id(frozenset(FACTORS))].set_index(["estimand", "era"])
    none = cells[cells["cell"] == cell_id(frozenset())].set_index(["estimand", "era"])
    rep = []
    for (est, era), ref in V1_REFERENCE.items():
        r = full.loc[(est, era)]
        rep.append({"featureset": featureset, "estimand": est, "era": era,
                    "v_none": float(none.loc[(est, era), "estimate"]),
                    "v_all_defects": float(r["estimate"]), "ci_low": float(r["ci_low"]),
                    "ci_high": float(r["ci_high"]), "v1_value": ref,
                    "v1_inside_ci": bool(r["ci_low"] <= ref <= r["ci_high"]),
                    "note": "v1 had no F1/F2 distinction; indicative comparison"})
    v1 = pd.DataFrame(rep)

    out_dir.mkdir(parents=True, exist_ok=True)
    cells = cells.drop(columns="_cell")
    for name, df in (("factorial_cells", cells), ("shapley", shap),
                     ("shapley_stability", stability), ("v1_reproduction", v1)):
        df.to_csv(out_dir / f"{name}.csv", index=False)
    logger.info("factorial summary %s written to %s", featureset, out_dir)
    return {"cells": cells, "shapley": shap, "stability": stability, "v1_reproduction": v1}
