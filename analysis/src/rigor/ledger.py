"""Claims ledger under the A1.2 conclusion rule (protocol Section 4).

A claim spans the eras of one contrast; an estimator passes only if every era passes (intersection
union). Wording follows :func:`rigor.conclusion.wording` with the leave-one-out column evaluated
within each estimator that passes in its own column, at the interval level of the claim.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ANCHORS
from .conclusion import WORDING, wording

IDENT = ["database", "featureset", "metric", "pair", "estimand"]
_LOO = {"t1": ("loo_t1_lo{}_min", "loo_t1_hi{}_max"), "t2a": ("loo_lo{}_min", "loo_hi{}_max")}


@dataclass(frozen=True)
class Claim:
    """``exclude``: upper bound below ``bound`` (one-sided: a gap below ``-bound`` is not tested);
    ``equivalent``: interval inside +/-``bound``."""
    kind: str
    bound: float
    level: int   # 95 for exclusion claims, 90 for equivalence claims


def _suffix(level: int) -> str:
    """Column infix of the leave-one-out bounds: the 95% T1 and T2a columns carry none."""
    return "" if level == 95 else str(level)


def _ok(lo: float, hi: float, claim: Claim) -> bool:
    if claim.kind == "exclude":
        return bool(hi < claim.bound)
    return bool(lo > -claim.bound and hi < claim.bound)


def _own(row: pd.Series, est: str, level: int) -> tuple[float, float]:
    return float(row[f"{est}_lo_{level}"]), float(row[f"{est}_hi_{level}"])


def _loo(row: pd.Series, est: str, level: int) -> tuple[float, float]:
    lo_name, hi_name = _LOO[est]
    s = _suffix(level)
    return float(row[lo_name.format(s)]), float(row[hi_name.format(s)])


def _k(fits: pd.DataFrame, claim: Claim) -> int:
    """Most fits, in any one feature set and era, whose own contrast lies beyond the claim bound."""
    c = fits["c"].to_numpy()
    beyond = (c >= claim.bound) if claim.kind == "exclude" else (np.abs(c) > claim.bound)
    keys = [fits[col].to_numpy() for col in ("featureset", "era") if col in fits.columns]
    return int(pd.Series(beyond).groupby(keys).sum().max())


def evaluate(cells: pd.DataFrame, fits: pd.DataFrame, claim: Claim) -> dict[str, object]:
    """Evaluate one claim from its cells (one row per era) and the matching per-fit contrasts.

    ``m_worst`` is the largest absolute interval endpoint over the estimators and their
    leave-one-out extremes (the bound to report when only a bound is claimed).
    """
    rows = [r for _, r in cells.iterrows()]
    lv = claim.level
    passes = {e: all(_ok(*_own(r, e, lv), claim) for r in rows) for e in ("t1", "t2a", "t2b")}
    t1, t2 = passes["t1"], passes["t2a"] and passes["t2b"]
    loo = all(all(_ok(*_loo(r, e, lv), claim) for r in rows) for e in ("t1", "t2a") if passes[e])
    worst = max(max(abs(v) for e in ("t1", "t2a", "t2b") for v in _own(r, e, lv))
                for r in rows)
    worst = max([worst] + [abs(v) for r in rows for e in ("t1", "t2a") for v in _loo(r, e, lv)])
    key = wording(t1, t2, loo)
    k = _k(fits, claim)
    n_fits = fits.groupby(["repeat", "fold"]).ngroups
    text = WORDING[key]
    if key == "in_expectation":
        text += (f" ({k} of {n_fits} fit-level point contrasts lie beyond the bound)" if k else
                 " (no fit-level point contrast lies beyond the bound; the interval exceeds it "
                 "through sampling width)")
    return {"t1": t1, "t2a": passes["t2a"], "t2b": passes["t2b"], "t2": t2, "loo": loo,
            "wording": key, "text": text, "k": k, "m_worst": float(worst),
            "cell_indices": ";".join(str(int(i)) for i in cells["cell_index"])}


def _families(g: pd.DataFrame) -> list[tuple[str, Claim]]:
    """Claim families that apply to the cells of one contrast."""
    first = g.iloc[0]
    out = []
    if first["metric"] == "slope" and first["pair"] == "RF-GB" and first["estimand"] == "A":
        out.append(("v1_gap_excluded", Claim("exclude", ANCHORS.v1_absolute_gap, 95)))
    if first["metric"] == "citl":
        out += [("citl_equivalence_headline", Claim("equivalent", ANCHORS.citl_margin, 90)),
                ("citl_equivalence_sensitivity", Claim("equivalent", ANCHORS.citl_margin_sensitivity, 90))]
    return out


def claims_for(cells: pd.DataFrame) -> list[tuple[str, str, Claim, pd.DataFrame]]:
    """Claims with their scope and the cells each covers.

    ``per_featureset``: all eras of a contrast within one feature set (descriptive).
    ``all_featuresets``: the same contrast over every feature set and era, which is the scope the
    protocol's intersection-union requires; only built when the contrast has several feature sets.
    The 0.19 exclusion applies to the RF-GB absolute slope contrast; equivalence applies to every
    CITL contrast at the headline and the sensitivity margin.
    """
    out = [(name, "per_featureset", claim, g)
           for _, g in cells.groupby(IDENT, sort=False) for name, claim in _families(g)]
    no_fs = [c for c in IDENT if c != "featureset"]
    for _, g in cells.groupby(no_fs, sort=False):
        if g["featureset"].nunique() > 1:
            out += [(name, "all_featuresets", claim, g) for name, claim in _families(g)]
    return out


def build_ledger(cells: pd.DataFrame, fits: pd.DataFrame) -> pd.DataFrame:
    """One row per claim and scope: identity, bound, estimator results, wording, source cells."""
    rows = []
    for name, scope, claim, g in claims_for(cells):
        first = g.iloc[0]
        f = fits.merge(g[IDENT + ["era"]].drop_duplicates(), on=IDENT + ["era"])
        fs = first["featureset"] if scope == "per_featureset" else ",".join(sorted(g["featureset"].unique()))
        rows.append({"claim": name, "scope": scope, "database": first["database"], "featureset": fs,
                     "metric": first["metric"], "pair": first["pair"], "estimand": first["estimand"],
                     "bound": claim.bound, "level": claim.level, "n_cells": len(g),
                     **evaluate(g, f, claim)})
    return pd.DataFrame(rows)


def _mark(ok: bool) -> str:
    return "pass" if ok else "fail"


def ledger_markdown(led: pd.DataFrame) -> str:
    """Markdown table of the ledger: one row per claim, with the source cell indices."""
    head = ["Claim", "Scope", "Database", "Features", "Contrast", "Bound", "T1", "T2", "Leave-one-out",
            "Permitted wording", "Largest bound", "Cells (influence_cells.csv)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in led.itertuples():
        lines.append("| " + " | ".join([
            r.claim, r.scope, r.database, r.featureset, f"{r.estimand}:{r.pair} ({r.metric})",
            f"{r.bound:g} ({r.level}%)", _mark(r.t1), _mark(r.t2), _mark(r.loo), r.text,
            f"{r.m_worst:.3f}", r.cell_indices]) + " |")
    return "\n".join(lines) + "\n"


def assert_outputs_unchanged(report: Path) -> None:
    """Raise if the column comparison written by ``run_loo90.py`` lists any changed column."""
    changed = {k: v for k, v in json.loads(Path(report).read_text()).items() if v}
    if changed:
        raise RuntimeError(f"Existing influence columns changed in the recomputation: {changed}")
