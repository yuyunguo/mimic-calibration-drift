"""A requested sensitivity must never silently resolve to zero runs."""

from __future__ import annotations

import pytest

from rigor.sensitivity import SPECS, select_featuresets


def test_returns_featuresets_the_spec_allows_in_requested_order() -> None:
    assert select_featuresets(SPECS["S2"], ("F2", "F1")) == ["F2", "F1"]
    assert select_featuresets(SPECS["S7"], ("F1", "F1+")) == ["F1+"]


def test_spec_with_no_matching_featureset_raises() -> None:
    with pytest.raises(ValueError, match="S7"):
        select_featuresets(SPECS["S7"], ("F1", "F2"))


def test_s14_rf_capacity_sweep_pins_only_rf_depth() -> None:
    from rigor.config import model_grids
    base = model_grids()
    for sid, depth in (("S14_d3", 3), ("S14_d5", 5), ("S14_d7", 7), ("S14_dNone", None)):
        spec = SPECS[sid]
        assert spec.featuresets == ("F2",) and spec.pairs == (("RF", "GB"),)
        assert spec.archs == ("RF", "GB")
        g = spec.grids()
        assert {c["max_depth"] for c in g["RF"]} == {depth}
        assert g["GB"] == base["GB"]
        assert {k for c in g["RF"] for k in c} == {k for c in base["RF"] for k in c}
