"""Claims ledger under the A1.2 conclusion rule (protocol Section 4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest

from rigor.ledger import Claim, assert_outputs_unchanged, build_ledger, evaluate, ledger_markdown

EXCL = Claim(kind="exclude", bound=0.19, level=95)
EQV = Claim(kind="equivalent", bound=0.05, level=90)

# Default intervals differ between levels on purpose: the 95% set passes the 0.19 exclusion but
# not the 0.05 equivalence; the 90% set passes both. A code path that reads the wrong level
# therefore changes a verdict instead of passing silently.
D95 = {"t1": (-0.10, 0.10), "t2a": (-0.05, 0.05), "t2b": (-0.05, 0.05)}
D90 = {"t1": (-0.04, 0.04), "t2a": (-0.03, 0.03), "t2b": (-0.03, 0.03)}
IDENT = {"database": "MIMIC", "featureset": "F2", "metric": "slope", "pair": "RF-GB", "estimand": "A"}


def _cell(era: object, idx: int, i95: Optional[dict] = None, i90: Optional[dict] = None,
          **ident: object) -> dict:
    """One influence_cells row. ``i95``/``i90`` override intervals by key (t1, t2a, t2b, loo_t1,
    loo_t2a); leave-one-out bounds default to the estimator's own interval at that level."""
    row: dict = {**IDENT, **ident, "era": era, "cell_index": idx}
    for level, base, over in ((95, D95, i95 or {}), (90, D90, i90 or {})):
        iv = {**base, **over}
        iv.setdefault("loo_t1", iv["t1"])
        iv.setdefault("loo_t2a", iv["t2a"])
        s = "" if level == 95 else "90"
        row.update({f"t1_lo_{level}": iv["t1"][0], f"t1_hi_{level}": iv["t1"][1],
                    f"t2a_lo_{level}": iv["t2a"][0], f"t2a_hi_{level}": iv["t2a"][1],
                    f"t2b_lo_{level}": iv["t2b"][0], f"t2b_hi_{level}": iv["t2b"][1],
                    f"loo_t1_lo{s}_min": iv["loo_t1"][0], f"loo_t1_hi{s}_max": iv["loo_t1"][1],
                    f"loo_lo{s}_min": iv["loo_t2a"][0], f"loo_hi{s}_max": iv["loo_t2a"][1]})
    return row


def _fits(era: object, values: list[float], **ident: object) -> pd.DataFrame:
    return pd.DataFrame({**IDENT, **ident, "era": era, "repeat": range(len(values)), "fold": 0, "c": values})


def _zeros(era: object, **ident: object) -> pd.DataFrame:
    return _fits(era, [0.0] * 25, **ident)


def test_all_estimators_pass_is_robust() -> None:
    cells = pd.DataFrame([_cell("e1", 0), _cell("e2", 1)])
    r = evaluate(cells, pd.concat([_zeros("e1"), _zeros("e2")]), EXCL)
    assert r["wording"] == "robust" and r["k"] == 0


def test_t1_fails_t2_and_loo_pass_is_in_expectation_with_fit_count() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i95={"t1": (-0.05, 0.34), "loo_t1": (-0.05, 0.343),
                                              "t2a": (-0.01, 0.087), "t2b": (-0.01, 0.088),
                                              "loo_t2a": (-0.01, 0.09)})])
    r = evaluate(cells, _fits("e1", [0.0] * 24 + [0.35]), EXCL)
    assert (r["t1"], r["t2"], r["loo"]) == (False, True, True)
    assert r["wording"] == "in_expectation" and r["k"] == 1
    assert "1 of 25 fit-level point contrasts lie beyond the bound" in r["text"]


def test_in_expectation_with_no_fit_beyond_the_bound_says_so_instead_of_zero_of_25() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i90={"t1": (-0.06, 0.02)})])
    r = evaluate(cells, _zeros("e1"), EQV)
    assert r["wording"] == "in_expectation" and r["k"] == 0
    assert "0 of 25" not in r["text"]
    assert "no fit-level point contrast lies beyond the bound" in r["text"]
    assert "sampling width" in r["text"]


def test_loo_failure_of_a_passing_t1_means_single_fit() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i95={"loo_t1": (-0.1, 0.25)})])
    r = evaluate(cells, _zeros("e1"), EXCL)
    assert (r["t1"], r["t2"], r["loo"]) == (True, True, False)
    assert r["wording"] == "single_fit"


def test_loo_failure_of_a_passing_t2a_means_single_fit_even_when_t1_loo_passes() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i95={"loo_t2a": (-0.05, 0.25)})])
    r = evaluate(cells, _zeros("e1"), EXCL)
    assert (r["t1"], r["t2"], r["loo"]) == (True, True, False)
    assert r["wording"] == "single_fit"


def test_no_passing_estimator_gives_bounded_only_not_single_fit() -> None:
    bad = (0.0, 0.5)
    cells = pd.DataFrame([_cell("e1", 0, i95={"t1": bad, "t2a": bad, "t2b": bad})])
    r = evaluate(cells, _fits("e1", [0.3] * 25), EXCL)
    assert (r["t1"], r["t2"], r["loo"]) == (False, False, True)
    assert r["wording"] == "bounded_only" and r["k"] == 25


def test_one_failing_era_fails_the_estimator() -> None:
    cells = pd.DataFrame([_cell("e1", 0), _cell("e2", 1, i95={"t1": (-0.1, 0.4), "loo_t1": (-0.1, 0.4)})])
    r = evaluate(cells, pd.concat([_zeros("e1"), _zeros("e2")]), EXCL)
    assert not r["t1"] and r["wording"] == "in_expectation"


def test_exclusion_reads_the_95_columns_not_the_90_columns() -> None:
    wide95 = {"t1": (-0.1, 0.30), "t2a": (-0.1, 0.30), "t2b": (-0.1, 0.30)}
    cells = pd.DataFrame([_cell("e1", 0, i95=wide95, i90={"t1": (-0.01, 0.05), "t2a": (-0.01, 0.05),
                                                           "t2b": (-0.01, 0.05)})])
    r = evaluate(cells, _zeros("e1"), EXCL)
    assert (r["t1"], r["t2"]) == (False, False) and r["wording"] == "bounded_only"


def test_equivalence_reads_the_90_columns_not_the_95_columns() -> None:
    wide95 = {"t1": (-0.3, 0.3), "t2a": (-0.3, 0.3), "t2b": (-0.3, 0.3)}
    ok = evaluate(pd.DataFrame([_cell("e1", 0, i95=wide95)]), _zeros("e1"), EQV)
    assert ok["wording"] == "robust"
    wide90 = {"t1": (-0.3, 0.3), "t2a": (-0.3, 0.3), "t2b": (-0.3, 0.3)}
    bad = evaluate(pd.DataFrame([_cell("e1", 0, i90=wide90)]), _zeros("e1"), EQV)
    assert bad["wording"] == "bounded_only"


def test_equivalence_leave_one_out_reads_the_90_level_columns() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i95={"loo_t1": (-0.01, 0.01), "loo_t2a": (-0.01, 0.01)},
                                i90={"loo_t1": (-0.2, 0.2)})])
    r = evaluate(cells, _zeros("e1"), EQV)
    assert (r["t1"], r["t2"], r["loo"]) == (True, True, False) and r["wording"] == "single_fit"
    cells = pd.DataFrame([_cell("e1", 0, i95={"loo_t1": (-0.5, 0.5), "loo_t2a": (-0.5, 0.5)})])
    assert evaluate(cells, _zeros("e1"), EQV)["wording"] == "robust"


def test_equivalence_is_two_sided() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i90={"t1": (-0.06, 0.02)})])
    assert not evaluate(cells, _zeros("e1"), EQV)["t1"]
    cells = pd.DataFrame([_cell("e1", 0, i90={"t1": (-0.02, 0.06)})])
    assert not evaluate(cells, _zeros("e1"), EQV)["t1"]


def test_k_is_the_most_fits_beyond_the_bound_in_any_one_era() -> None:
    cells = pd.DataFrame([_cell("e1", 0), _cell("e2", 1)])
    fits = pd.concat([_fits("e1", [0.0] * 23 + [0.3, 0.3]), _fits("e2", [0.0] * 24 + [0.3])])
    assert evaluate(cells, fits, EXCL)["k"] == 2


def test_equivalence_counts_fits_beyond_the_margin_in_either_direction() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i90={"t1": (-0.06, 0.02)})])
    r = evaluate(cells, _fits("e1", [0.0] * 23 + [0.06, -0.07]), EQV)
    assert r["k"] == 2 and r["wording"] == "in_expectation"


def test_m_worst_is_driven_by_a_leave_one_out_lower_endpoint() -> None:
    cells = pd.DataFrame([_cell("e1", 0, i95={"loo_t2a": (-0.21, 0.05)})])
    assert evaluate(cells, _zeros("e1"), EXCL)["m_worst"] == pytest.approx(0.21)


def test_ledger_row_records_source_cells_and_worst_bound() -> None:
    cells = pd.DataFrame([_cell("e1", 7, i90={"t1": (-0.03, 0.04)}),
                          _cell("e2", 8, i90={"t1": (-0.02, 0.06)})])
    r = evaluate(cells, pd.concat([_zeros("e1"), _zeros("e2")]), EQV)
    assert r["cell_indices"] == "7;8" and r["m_worst"] == pytest.approx(0.06)


def _frames(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.DataFrame(rows)
    fits = pd.concat([_zeros(r["era"], **{k: r[k] for k in IDENT}) for r in rows], ignore_index=True)
    return cells, fits


def test_build_ledger_covers_exclusion_and_both_citl_margins_per_feature_set() -> None:
    cells, fits = _frames([_cell("e1", 0), _cell("e2", 1),
                           _cell("e1", 2, metric="citl", pair="GB-LR", estimand="D")])
    led = build_ledger(cells, fits)
    assert sorted(led["claim"]) == ["citl_equivalence_headline", "citl_equivalence_sensitivity",
                                    "v1_gap_excluded"]
    by = led.set_index("claim")
    assert by.loc["v1_gap_excluded", "n_cells"] == 2 and by.loc["citl_equivalence_sensitivity", "bound"] == 0.10
    assert set(led["scope"]) == {"per_featureset"}


def test_aggregate_row_applies_the_rule_across_feature_sets() -> None:
    f1 = [_cell("e1", 0, featureset="F1"), _cell("e2", 1, featureset="F1")]
    f2 = [_cell("e1", 2, featureset="F2", i95={"t1": (-0.05, 0.34), "loo_t1": (-0.05, 0.343)}),
          _cell("e2", 3, featureset="F2")]
    cells, fits = _frames(f1 + f2)
    led = build_ledger(cells, fits)
    per = led[led.scope == "per_featureset"].set_index("featureset")["wording"].to_dict()
    assert per == {"F1": "robust", "F2": "in_expectation"}
    agg = led[led.scope == "all_featuresets"]
    assert len(agg) == 1
    row = agg.iloc[0]
    assert row["featureset"] == "F1,F2" and row["wording"] == "in_expectation"
    assert row["n_cells"] == 4 and row["cell_indices"] == "0;1;2;3"


def test_aggregate_k_counts_within_each_feature_set_and_era_not_across_them() -> None:
    f1 = [_cell("e1", 0, featureset="F1")]
    f2 = [_cell("e1", 1, featureset="F2")]
    cells = pd.DataFrame(f1 + f2)
    fits = pd.concat([_fits("e1", [0.0] * 24 + [0.3], featureset="F1"),
                      _fits("e1", [0.0] * 24 + [0.3], featureset="F2")], ignore_index=True)
    agg = build_ledger(cells, fits)
    assert agg[agg.scope == "all_featuresets"].iloc[0]["k"] == 1


def test_numeric_era_merges_through_build_ledger() -> None:
    cells, fits = _frames([_cell(2015, 60, database="eICU")])
    led = build_ledger(cells, fits)
    assert len(led) == 1 and led.iloc[0]["wording"] == "robust" and led.iloc[0]["k"] == 0


def test_markdown_table_has_one_row_per_claim_with_source_cells() -> None:
    cells, fits = _frames([_cell("e1", 24, i95={"t1": (0.0, 0.34), "loo_t1": (0.0, 0.343)}), _cell("e2", 25)])
    md = ledger_markdown(build_ledger(cells, fits))
    lines = md.strip().splitlines()
    assert len(lines) == 3 and "fail" in lines[2] and "24;25" in lines[2] and "0.343" in lines[2]


def test_changed_columns_report_blocks_the_ledger(tmp_path: Path) -> None:
    ok, bad = tmp_path / "ok.json", tmp_path / "bad.json"
    ok.write_text(json.dumps({"MIMIC_F1": [], "eICU_F2": []}))
    bad.write_text(json.dumps({"MIMIC_F1": [], "MIMIC_F2": ["loo_hi_max"]}))
    assert_outputs_unchanged(ok)
    with pytest.raises(RuntimeError, match="MIMIC_F2"):
        assert_outputs_unchanged(bad)
    with pytest.raises(FileNotFoundError):
        assert_outputs_unchanged(tmp_path / "missing.json")
