"""Plausibility audit and S13 value-handling variants (Addendum A1.2, protocol L1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.config import FEATURES
from rigor.pipelines import make_preprocessor
from rigor.plausibility import (
    apply_variant, audit_table, percentile_bounds, range_summary, unbounded_clip,
)

CLIP = {"hr_first": (20.0, 300.0), "spo2_first": (50.0, 100.0)}


def _frames() -> dict[str, pd.DataFrame]:
    a = pd.DataFrame({"hr_first": [80.0, 10.0, np.nan, 90.0], "spo2_first": [97.0] * 4})
    b = pd.DataFrame({"hr_first": [80.0, 400.0, 500.0, 10.0], "spo2_first": [97.0] * 4})
    return {"E1": a, "E2": b}


def test_audit_counts_below_above_missing() -> None:
    t = audit_table(_frames(), CLIP).set_index(["variable", "era"])
    r = t.loc[("hr_first", "E2")]
    assert (r.n, r.n_missing, r.n_below, r.n_above) == (4, 0, 1, 2)
    assert t.loc[("hr_first", "E1")].n_missing == 1
    assert t.loc[("hr_first", "E1")].prop_clipped == pytest.approx(1 / 3)


def test_flag_needs_two_fold_difference_and_count_floor() -> None:
    t = audit_table(_frames(), CLIP)
    assert not t.flag.any()                     # 3 clipped values: below the floor of 20
    big = {"E1": pd.DataFrame({"hr_first": np.r_[np.full(980, 80.0), np.full(20, 5.0)]}),
           "E2": pd.DataFrame({"hr_first": np.r_[np.full(940, 80.0), np.full(60, 5.0)]})}
    f = audit_table(big, {"hr_first": (20.0, 300.0)})
    assert f.flag.all()                         # 2% vs 6%, larger era has 60 clipped


def test_range_summary_columns() -> None:
    s = range_summary(_frames(), ["hr_first"])
    assert {"min", "p1", "median", "p99", "max"} <= set(s.columns)


def test_unbounded_clip_disables_then_restores() -> None:
    before = dict(FEATURES.clip_ranges)
    df = pd.DataFrame({"hr_first": [1000.0, 80.0]})
    with unbounded_clip():
        out = make_preprocessor(["hr_first"]).fit(df).transform(df)
        assert out[0, 0] == 1000.0
    assert FEATURES.clip_ranges == before
    out = make_preprocessor(["hr_first"]).fit(df).transform(df)
    assert out[0, 0] == 300.0


def test_variant_c_sets_outside_bounds_missing() -> None:
    df = _frames()["E2"]
    out = apply_variant(df, "S13c", CLIP, {})
    assert out["hr_first"].isna().tolist() == [False, True, True, True]
    assert df["hr_first"].notna().all()         # input not mutated


def test_variant_b_percentiles_come_from_given_rows_only() -> None:
    train = pd.DataFrame({"hr_first": np.arange(1, 1001, dtype=float)})
    b = percentile_bounds(train, ["hr_first"])
    assert b["hr_first"] == pytest.approx((5.995, 995.005), rel=1e-3)
    test = pd.DataFrame({"hr_first": [0.0, 500.0, 5000.0]})
    out = apply_variant(test, "S13b", {}, b)
    assert out["hr_first"].tolist() == pytest.approx([b["hr_first"][0], 500.0, b["hr_first"][1]])
