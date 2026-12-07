"""Every sensitivity spec builds the intended task from the cached MIMIC frame (no model fitting)."""

from __future__ import annotations

import pandas as pd
import pytest

from rigor.config import CACHE_ROOT, ERAS
from rigor.sensitivity import SPECS, build_spec_task

CACHE = CACHE_ROOT / "mimic_frame_lb365.pkl"
pytestmark = pytest.mark.skipif(not CACHE.exists(), reason="cohort cache not built")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_pickle(CACHE)


def test_s5_ayg_reproduces_v1_era_sizes(frame) -> None:
    t = build_spec_task(SPECS["S5"], "F1", frame)
    assert len(t.dev) == 16348
    assert {e: len(d) for e, d in t.eras.items()} == {
        "2008 - 2010": 27195, "2011 - 2013": 17673, "2017 - 2019": 14434, "2020 - 2022": 9592}


def test_s3_one_admission_per_patient(frame) -> None:
    t = build_spec_task(SPECS["S3"], "F1", frame)
    for df in [t.dev, *t.eras.values()]:
        assert df["subject_id"].is_unique


def test_s2_adds_leaky_column_and_s6b_adds_history_columns(frame) -> None:
    assert "n_diagnoses_all" in build_spec_task(SPECS["S2"], "F1", frame).cols
    assert {"n_prior_dx", "prior_icd10_frac"} <= set(build_spec_task(SPECS["S6b"], "F1", frame).cols)


def test_s7_has_vitals_but_no_sofa_and_no_landmark(frame) -> None:
    t = build_spec_task(SPECS["S7"], "F1+", frame)
    assert "hr_first" in t.cols and "sofa_day1" not in t.cols
    assert len(t.dev) == 11150  # no 24-hour landmark applied


def test_s10_outcome_and_s11_exclusion(frame) -> None:
    assert build_spec_task(SPECS["S10"], "F1", frame).y_col == "mortality_30d"
    base = build_spec_task(SPECS["S2"], "F1", frame)
    s11 = build_spec_task(SPECS["S11"], "F1", frame)
    assert len(base.eras["2020 - 2022"]) - len(s11.eras["2020 - 2022"]) == 585
    assert s11.eras["2020 - 2022"]["covid_u071"].sum() == 0
    assert len(s11.eras["2017 - 2019"]) == len(base.eras["2017 - 2019"])


def test_s12_est_assigns_all_five_eras(frame) -> None:
    t = build_spec_task(SPECS["S12"], "F1", frame)
    assert len(t.dev) > 0 and set(t.eras) == set(ERAS.tests)


def test_grid_presets() -> None:
    v1 = SPECS["S4"].grids()
    assert v1["GB"][0]["n_estimators"] == 100 and v1["RF"][0]["max_depth"] == 5
    dm = SPECS["S9b"].grids()
    assert {c["max_depth"] for c in dm["RF"]} == {3} and {c["max_depth"] for c in dm["GB"]} == {5}
    assert len(dm["RF"]) == 4 and len(dm["GB"]) == 4


def test_f1_only_specs_reject_f2(frame) -> None:
    with pytest.raises(ValueError):
        build_spec_task(SPECS["S6a"], "F2", frame)
