"""Pre-registered sensitivity analyses S2-S12 (Section 9) as declarative run specifications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import pandas as pd

from .config import ARCHS, EXTENSION_ARCHS, V1_PARAMS, model_grids
from .stable import a3_grids
from .task import Task, build_task


def _v1_grids() -> dict[str, list[dict[str, Any]]]:
    return {a: [dict(V1_PARAMS[a])] for a in ARCHS}


def _depth_matched() -> dict[str, list[dict[str, Any]]]:
    g = model_grids()
    return {"RF": [c for c in _grid_with_depth(g["RF"], 3)],
            "GB": [c for c in _grid_with_depth(g["GB"], 5)], "LR": g["LR"]}


def _grid_with_depth(grid: list[dict[str, Any]], depth: Optional[int]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for c in grid:
        d = {**c, "max_depth": depth}
        key = str(sorted(d.items(), key=lambda kv: kv[0]))
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def _rf_depth(depth: Optional[int]) -> Callable[[], dict[str, list[dict[str, Any]]]]:
    """Grids that pin only the random-forest depth; GB keeps its primary grid (S14)."""
    def grids() -> dict[str, list[dict[str, Any]]]:
        g = model_grids()
        return {"RF": _grid_with_depth(g["RF"], depth), "GB": g["GB"]}
    return grids


S15_RF_DEPTHS: tuple[int, ...] = (5, 7, 10)
S15_RF_LEAVES: tuple[int, ...] = (100, 200, 400)


def _regularized_trees() -> dict[str, list[dict[str, Any]]]:
    """S15 (Addendum A2): stricter random-forest grid (no unlimited depth, larger leaves) and
    one-standard-error early stopping for gradient boosting on its primary grid; LR unchanged."""
    g = model_grids()
    rf = [{"n_estimators": 500, "max_depth": d, "min_samples_leaf": leaf, "max_features": mf}
          for d in S15_RF_DEPTHS for leaf in S15_RF_LEAVES for mf in ("sqrt", 1.0)]
    gb = [{**c, "_round_rule": "one_se"} for c in g["GB"]]
    return {"RF": rf, "GB": gb, "LR": g["LR"]}


@dataclass(frozen=True)
class Spec:
    sid: str
    description: str
    featuresets: tuple[str, ...] = ("F1", "F2")
    design: str = "CAL"
    outcome: str = "hospital_expire_flag"
    one_per: bool = False
    extra_cols: tuple[str, ...] = ()
    exclude_covid_era: Optional[str] = None
    lookback_days: int = 365
    grids: Optional[Callable[[], dict[str, list[dict[str, Any]]]]] = None
    archs: tuple[str, ...] = ARCHS
    pairs: tuple[tuple[str, str], ...] = (("RF", "GB"), ("RF", "LR"))
    grouped_split: bool = True
    tags: dict[str, Any] = field(default_factory=dict)


SPECS: dict[str, Spec] = {s.sid: s for s in [
    Spec("S2", "Original leaky all-codes n_diagnoses added", extra_cols=("n_diagnoses_all",)),
    Spec("S3", "One admission per patient", one_per=True),
    Spec("S4", "Original a-priori hyperparameters", grids=_v1_grids),
    Spec("S5", "AYG eras (v1 definition): all admissions by anchor-year group", design="AYG"),
    Spec("S6a", "Unbounded prior-history look-back", featuresets=("F1",), lookback_days=36500),
    Spec("S6b", "Raw prior diagnosis count and ICD-10 share added", featuresets=("F1",),
         extra_cols=("n_prior_dx", "prior_icd10_frac")),
    Spec("S7", "Admission-time augmented: F1 plus first vitals/labs, no SOFA, no landmark",
         featuresets=("F1+",)),
    Spec("S9a", "XGBoost extension", archs=ARCHS + EXTENSION_ARCHS,
         pairs=(("RF", "GB"), ("RF", "LR"), ("RF", "XGB"), ("GB", "XGB"))),
    Spec("S9b", "Depth-matched RF (depth 3) and GB (depth 5)", grids=_depth_matched),
    *[Spec(f"S14_d{d}", f"RF capacity sweep: RF depth {d}, GB tuned as in the primary",
           featuresets=("F2",), grids=_rf_depth(d), archs=("RF", "GB"), pairs=(("RF", "GB"),))
      for d in (3, 5, 7, None)],
    Spec("S15", "Regularized F2 tree ensembles: stricter RF grid, one-SE early stopping for GB",
         featuresets=("F2",), grids=_regularized_trees),
    Spec("A3", "Dynamics-constrained retraining of all architectures (Addendum A3)",
         grids=a3_grids),
    Spec("S10", "30-day mortality outcome", outcome="mortality_30d"),
    Spec("S11", "2020-22 excluding admissions coded U07.1", exclude_covid_era="2020 - 2022"),
    Spec("S12", "EST eras: estimated calendar year", design="EST"),
]}


def select_featuresets(spec: Spec, requested: Sequence[str]) -> list[str]:
    """The requested feature sets the spec is defined for; raises if there are none, so a
    requested sensitivity can never silently run nothing."""
    chosen = [f for f in requested if f in spec.featuresets]
    if not chosen:
        raise ValueError(f"{spec.sid} is defined for {list(spec.featuresets)}, "
                         f"none of which was requested: {list(requested)}")
    return chosen


def build_spec_task(spec: Spec, featureset: str, frame: pd.DataFrame) -> Task:
    """The task for one sensitivity specification and feature set."""
    if featureset not in spec.featuresets:
        raise ValueError(f"{spec.sid} is not defined for {featureset}")
    return build_task(frame, spec.design, featureset, spec.outcome, spec.one_per,
                      spec.exclude_covid_era, spec.extra_cols,
                      name=f"{spec.sid}_{spec.design}_{featureset}_{spec.outcome}")
