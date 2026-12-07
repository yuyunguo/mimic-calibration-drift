"""eICU-CRD v2.0 cohort for external temporal and geographic validation (Section 10).

Development year 2014, temporal test year 2015. Patients are grouped by ``uniquepid``; patients who
appear in both years are removed from the 2015 test set so no patient spans development and test.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import CACHE_ROOT
from .db import connect, query_df
from .task import Task

logger = logging.getLogger(__name__)

PATIENT_SQL = """
SELECT p.patientunitstayid, p.uniquepid, p.hospitalid, p.gender, p.age,
       p.hospitaldischargeyear AS year, p.unitadmitsource, p.hospitaldischargestatus,
       p.unitdischargeoffset, p.unitdischargestatus, h.region
FROM eicu_crd.patient p LEFT JOIN eicu_crd.hospital h USING (hospitalid)
WHERE p.unitvisitnumber = 1 AND p.hospitaldischargestatus IN ('Alive', 'Expired')
"""

DX_SQL = """
SELECT patientunitstayid,
       COUNT(*) FILTER (WHERE diagnosisoffset <= 60)   AS n_dx_60,
       COUNT(*) FILTER (WHERE diagnosisoffset <= 1440) AS n_dx_1440
FROM eicu_crd.diagnosis GROUP BY patientunitstayid
"""

APACHE_SQL = """
SELECT patientunitstayid, predictedhospitalmortality::float AS apache_iva
FROM eicu_crd.apachepatientresult
WHERE apacheversion = 'IVa' AND predictedhospitalmortality ~ '^[0-9]*[.]?[0-9]+$'
"""

DEV_YEAR, TEST_YEAR = 2014, 2015
LANDMARK_MIN = 1440


def _parse_age(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace({"> 89": "90"}), errors="coerce")


def build_eicu_frame(cache: Optional[Path] = None, refresh: bool = False) -> pd.DataFrame:
    """Admission-level eICU frame (first unit visit, adults, known outcome); cached on disk."""
    cache = cache or CACHE_ROOT / "eicu_frame.pkl"
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)
    conn = connect("EICU_DBNAME")
    try:
        df = query_df(conn, PATIENT_SQL)
        dx = query_df(conn, DX_SQL)
        ap = query_df(conn, APACHE_SQL)
    finally:
        conn.close()
    df["age"] = _parse_age(df["age"])
    df = df[df["age"].notna() & (df["age"] >= 18)].copy()
    df = df.merge(dx, on="patientunitstayid", how="left").merge(ap, on="patientunitstayid",
                                                                how="left")
    df[["n_dx_60", "n_dx_1440"]] = df[["n_dx_60", "n_dx_1440"]].fillna(0).astype(int)
    df["gender_male"] = (df["gender"] == "Male").astype(int)
    df["is_emergency"] = (df["unitadmitsource"] == "Emergency Department").astype(int)
    df["died"] = (df["hospitaldischargestatus"] == "Expired").astype(int)
    df["subject_id"] = df["uniquepid"]
    df["survived_icu_24h"] = ((df["unitdischargeoffset"] >= LANDMARK_MIN)
                              & ~((df["unitdischargestatus"] == "Expired")
                                  & (df["unitdischargeoffset"] < LANDMARK_MIN))).astype(int)
    df["apache_iva"] = df["apache_iva"].where(df["apache_iva"] >= 0)
    df = df.reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def patients_in_both_years(df: pd.DataFrame) -> set:
    n = df.groupby("uniquepid")["year"].nunique()
    return set(n[n > 1].index)


def build_eicu_task(
    frame: pd.DataFrame, featureset: str = "F1", exclude_regions: tuple[str, ...] = (),
    only_regions: tuple[str, ...] = (), name: Optional[str] = None,
) -> Task:
    """2014 development, 2015 test. F1 uses diagnoses entered within 60 min; F2 adds <= 24 h with
    the 24-hour landmark. ``only_regions``/``exclude_regions`` implement leave-one-region-out."""
    df = frame.copy()
    if featureset == "F2":
        df = df[df["survived_icu_24h"] == 1]
    cols = ("age", "gender_male", "is_emergency", "n_dx_60")
    if featureset == "F2":
        cols = cols + ("n_dx_1440",)
    dev = df[df["year"] == DEV_YEAR]
    test = df[df["year"] == TEST_YEAR]
    both = patients_in_both_years(frame)
    test = test[~test["uniquepid"].isin(both)]
    if only_regions:
        test = test[test["region"].isin(only_regions)]
    if exclude_regions:
        dev = dev[~dev["region"].isin(exclude_regions)]
    label = name or f"eICU_{featureset}"
    return Task(label, cols, "died", dev.reset_index(drop=True),
                {"2015": test.reset_index(drop=True)})
