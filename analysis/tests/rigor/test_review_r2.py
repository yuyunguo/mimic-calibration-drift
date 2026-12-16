"""Addendum A3 summaries: gaps from fit metrics, Holm within the eight, and the decision rule."""

from __future__ import annotations

import pandas as pd

from rigor.config import ERAS
from rigor.review_r2 import decision_rule, exclusion_verdicts, fit_gaps, gap_summary, holm_eight


def _contrasts(p_rf_lr_a: float) -> pd.DataFrame:
    rows = []
    for pair in ("RF-GB", "RF-LR"):
        for est in ("A", "D"):
            for era in ERAS.tests:
                p = p_rf_lr_a if (pair, est) == ("RF-LR", "A") else 0.6
                rows.append({"contrast": f"{est}:{pair}", "era": era, "estimate": 0.1,
                             "ci_low": -0.1, "ci_high": 0.3, "p": p})
    return pd.DataFrame(rows)


def _bounds(hi: float) -> pd.DataFrame:
    return pd.DataFrame([{"pair": "RF-GB", "estimand": "A", "era": e, "t1_lo95_all": -0.1,
                          "t1_hi95_all": hi, "t2a_lo95_all": -0.05, "t2a_hi95_all": 0.08}
                         for e in ERAS.prospective])


def test_holm_eight_uses_only_prospective_primary_cells() -> None:
    h = holm_eight(_contrasts(0.001))
    assert len(h) == 8 and set(h.era) == set(ERAS.prospective)
    assert h[h.contrast == "A:RF-LR"].supported8.all()
    assert not h[h.contrast == "A:RF-GB"].supported8.any()


def test_exclusion_verdicts() -> None:
    v = exclusion_verdicts(_bounds(0.30))
    assert not v[v.interval == "T1"].excludes.any() and v[v.interval == "T2A"].excludes.all()


def test_decision_rule_flags_changes() -> None:
    d = decision_rule({"contrasts": _contrasts(0.6), "bounds": _bounds(0.30)},
                      {"contrasts": _contrasts(0.001), "bounds": _bounds(0.15)})
    changed = d[d.changed]
    assert set(changed.kind) == {"Holm support", "0.19 exclusion"} and len(changed) == 4


def test_gaps() -> None:
    fm = pd.DataFrame([{"repeat": 0, "fold": k, "arch": "RF", "set": s, "log_loss": ll,
                        "auroc": 0.8, "accuracy": 0.9, "prevalence": 0.1}
                       for k in range(2) for s, ll in (("train", 0.22), ("heldout", 0.27))])
    s = gap_summary(fit_gaps(fm, "x"))
    assert abs(s.gap_mean.iloc[0] - 0.05) < 1e-12
    assert not s.meets_a3_gap.iloc[0]
