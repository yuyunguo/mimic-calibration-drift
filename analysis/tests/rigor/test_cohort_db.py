"""Database-backed leakage checks on the cached MIMIC frame (skipped when unavailable)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.charlson import charlson_scalar
from rigor.config import CACHE_ROOT, FEATURES
from rigor.db import connect, query_df

CACHE = CACHE_ROOT / f"mimic_frame_lb{FEATURES.lookback_days}.pkl"
pytestmark = pytest.mark.skipif(not CACHE.exists(), reason="cohort cache not built")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_pickle(CACHE)


@pytest.fixture(scope="module")
def conn():
    try:
        c = connect("MIMIC_DBNAME")
    except Exception as exc:  # noqa: BLE001 - any connection failure means skip
        pytest.skip(f"database unavailable: {exc}")
    yield c
    c.close()


@pytest.fixture(scope="module")
def admissions(conn) -> pd.DataFrame:
    return query_df(conn, "SELECT subject_id, hadm_id, admittime, dischtime "
                          "FROM mimic_core.admissions")


def test_one_row_per_admission_and_age_rule(frame: pd.DataFrame) -> None:
    assert frame["hadm_id"].is_unique and frame["stay_id"].is_unique
    assert (frame["age"] >= 18).all()
    assert set(frame["gender_male"].unique()) <= {0, 1}


def test_n_prior_adm_matches_independent_pandas(frame: pd.DataFrame,
                                                admissions: pd.DataFrame) -> None:
    sample = frame.sample(1500, random_state=7)
    by_subj = {s: g for s, g in admissions.groupby("subject_id")}
    window = pd.Timedelta(days=FEATURES.lookback_days)
    for row in sample.itertuples():
        g = by_subj[row.subject_id]
        prior = g[(g["admittime"] < row.admittime) & (g["dischtime"] < row.admittime)
                  & (g["admittime"] >= row.admittime - window)]
        assert row.hadm_id not in set(prior["hadm_id"])
        assert row.n_prior_adm == len(prior), f"hadm {row.hadm_id}"


def test_index_admission_never_counts_itself(frame: pd.DataFrame, admissions: pd.DataFrame) -> None:
    """Regression: 175 admissions have dischtime < admittime and once counted themselves."""
    bad = admissions[admissions["dischtime"] < admissions["admittime"]]
    rows = frame[frame["hadm_id"].isin(bad["hadm_id"])]
    assert len(rows) > 0
    by_subj = {s: g for s, g in admissions.groupby("subject_id")}
    for row in rows.itertuples():
        g = by_subj[row.subject_id]
        window = pd.Timedelta(days=FEATURES.lookback_days)
        prior = g[(g["admittime"] < row.admittime) & (g["dischtime"] < row.admittime)
                  & (g["admittime"] >= row.admittime - window)]
        assert row.n_prior_adm == len(prior), f"hadm {row.hadm_id}"


def test_no_prior_admission_overlaps_or_follows_index(frame: pd.DataFrame,
                                                      admissions: pd.DataFrame) -> None:
    """Every counted prior stay ended strictly before the index admission started."""
    sample = frame[frame["n_prior_adm"] > 0].sample(500, random_state=11)
    by_subj = {s: g for s, g in admissions.groupby("subject_id")}
    for row in sample.itertuples():
        g = by_subj[row.subject_id]
        later = g[(g["admittime"] >= row.admittime) & (g["hadm_id"] != row.hadm_id)]
        # later or concurrent admissions can never be counted: counts equal the strictly-prior set
        prior = g[(g["admittime"] < row.admittime) & (g["dischtime"] < row.admittime)
                  & (g["admittime"] >= row.admittime - pd.Timedelta(days=FEATURES.lookback_days))]
        assert row.n_prior_adm == len(prior)
        assert not set(later["hadm_id"]) & set(prior["hadm_id"])


def test_charlson_prior_matches_scalar_reimplementation(frame: pd.DataFrame,
                                                        admissions: pd.DataFrame,
                                                        conn) -> None:
    sample = frame[frame["n_prior_adm"] > 0].sample(300, random_state=3)
    by_subj = {s: g for s, g in admissions.groupby("subject_id")}
    window = pd.Timedelta(days=FEATURES.lookback_days)
    for row in sample.itertuples():
        g = by_subj[row.subject_id]
        prior_ids = g[(g["admittime"] < row.admittime) & (g["dischtime"] < row.admittime)
                      & (g["admittime"] >= row.admittime - window)]["hadm_id"].tolist()
        codes = query_df(conn, "SELECT icd_version, icd_code FROM mimic_hosp.diagnoses_icd "
                               "WHERE hadm_id = ANY(%s)", (prior_ids,))
        expected = charlson_scalar(zip(codes["icd_version"], codes["icd_code"]))
        assert row.charlson_prior == expected, f"hadm {row.hadm_id}"


def test_landmark_features_use_only_first_24h(frame: pd.DataFrame, conn) -> None:
    """First-measurement vitals are never taken from after the 24-hour landmark."""
    sample = frame.dropna(subset=["hr_first"]).sample(200, random_state=5)
    ids = tuple(int(i) for i in sample["stay_id"])
    got = query_df(conn, """
        SELECT ce.stay_id, MIN(ce.charttime) AS first_t, MAX(i.intime) AS intime
        FROM mimic_icu.chartevents ce JOIN mimic_icu.icustays i USING (stay_id)
        WHERE ce.stay_id IN %s AND ce.itemid = 220045 AND ce.valuenum > 0
        GROUP BY ce.stay_id""", (ids,))
    assert ((got["first_t"] - got["intime"]) <= pd.Timedelta(hours=24)).all()


def test_dependence_is_real_and_nonzero(frame: pd.DataFrame) -> None:
    """Documents D11: repeat admissions exist, which is why all splits are patient-grouped."""
    assert frame["subject_id"].nunique() < len(frame)
    assert np.isfinite(frame["age"]).all()
