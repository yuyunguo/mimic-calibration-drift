"""MIMIC-IV v3.1 cohort and feature extraction (pre-registration Sections 4-5).

One row per hospital admission with a first ICU stay, for all adult admissions. Era definitions
(CAL / AYG / EST) are applied afterwards in :mod:`rigor.design`, so a single cached frame serves
the primary analysis and every sensitivity analysis.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .charlson import charlson_by_key
from .config import CACHE_ROOT, FEATURES
from .db import connect, query_df

logger = logging.getLogger(__name__)

FIRST_ICU_CTE = """
icu AS (
    SELECT ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime, ie.outtime,
           ROW_NUMBER() OVER (PARTITION BY ie.hadm_id ORDER BY ie.intime) AS icu_seq
    FROM mimic_icu.icustays ie
),
c AS (
    SELECT icu.*, a.admittime
    FROM icu JOIN mimic_core.admissions a USING (hadm_id)
    WHERE icu.icu_seq = 1
)
"""

BASE_SQL = f"""
WITH {FIRST_ICU_CTE}
SELECT c.subject_id, c.hadm_id, c.stay_id, c.intime, c.outtime, a.admittime, a.dischtime,
       a.deathtime, a.admission_type, a.hospital_expire_flag,
       p.gender, p.anchor_age, p.anchor_year, p.anchor_year_group, p.dod
FROM c
JOIN mimic_core.admissions a ON a.hadm_id = c.hadm_id
JOIN mimic_core.patients p ON p.subject_id = c.subject_id
"""

PRIOR_SQL = f"""
WITH {FIRST_ICU_CTE}
SELECT c.hadm_id AS index_hadm, pr.hadm_id AS prior_hadm
FROM c
JOIN mimic_core.admissions pr
  ON pr.subject_id = c.subject_id
 AND pr.hadm_id <> c.hadm_id
 AND pr.admittime < c.admittime
 AND pr.dischtime < c.admittime
 AND pr.admittime >= c.admittime - (%s * INTERVAL '1 day')
"""

PRIOR_CODES_SQL = f"""
WITH {FIRST_ICU_CTE}
SELECT c.hadm_id AS index_hadm, d.icd_version, d.icd_code
FROM c
JOIN mimic_core.admissions pr
  ON pr.subject_id = c.subject_id
 AND pr.hadm_id <> c.hadm_id
 AND pr.admittime < c.admittime
 AND pr.dischtime < c.admittime
 AND pr.admittime >= c.admittime - (%s * INTERVAL '1 day')
JOIN mimic_hosp.diagnoses_icd d ON d.hadm_id = pr.hadm_id
"""

VITALS_SQL = f"""
WITH {FIRST_ICU_CTE}
SELECT DISTINCT ON (ce.stay_id, g.grp) ce.stay_id, g.grp, ce.valuenum
FROM c
JOIN mimic_icu.chartevents ce ON ce.stay_id = c.stay_id
JOIN (VALUES (220045, 'hr_first'), (220050, 'sbp_first'), (220179, 'sbp_first'),
             (220210, 'rr_first'), (220277, 'spo2_first')) AS g(itemid, grp)
  ON g.itemid = ce.itemid
WHERE ce.valuenum IS NOT NULL AND ce.valuenum > 0
  AND ce.charttime <= c.intime + INTERVAL '24 hours'
ORDER BY ce.stay_id, g.grp, ce.charttime
"""

LABS_SQL = f"""
WITH {FIRST_ICU_CTE}
SELECT DISTINCT ON (le.hadm_id, g.grp) le.hadm_id, g.grp, le.valuenum
FROM c
JOIN mimic_hosp.labevents le ON le.hadm_id = c.hadm_id
JOIN (VALUES (50912, 'creatinine_first'), (51301, 'wbc_first')) AS g(itemid, grp)
  ON g.itemid = le.itemid
WHERE le.valuenum IS NOT NULL AND le.valuenum > 0
  AND le.charttime <= c.intime + INTERVAL '24 hours'
ORDER BY le.hadm_id, g.grp, le.charttime
"""

SOFA_SQL = f"""
WITH {FIRST_ICU_CTE}
SELECT s.stay_id, MAX(s.sofa_24hours) AS sofa_day1
FROM c JOIN mimic_derived.sofa s ON s.stay_id = c.stay_id
WHERE s.hr BETWEEN 0 AND 24
GROUP BY s.stay_id
"""

COVID_SQL = """
SELECT DISTINCT hadm_id, 1 AS covid_u071 FROM mimic_hosp.diagnoses_icd
WHERE icd_version = 10 AND TRIM(icd_code) = 'U071'
"""

LEAKY_DX_SQL = """
SELECT hadm_id, COUNT(*) AS n_diagnoses_all FROM mimic_hosp.diagnoses_icd GROUP BY hadm_id
"""

EMERGENCY_TYPES = ("EW EMER.", "DIRECT EMER.", "URGENT")
AGE_CENSOR = 91  # MIMIC-IV reports anchor_age 91 for patients older than 89


def _pivot(long: pd.DataFrame, key: str) -> pd.DataFrame:
    return long.pivot(index=key, columns="grp", values="valuenum").reset_index()


def _derive_basics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["offset"] = out["admittime"].dt.year - out["anchor_year"]
    raw_age = out["anchor_age"] + out["offset"]
    out["age_censored"] = (out["anchor_age"] >= AGE_CENSOR).astype(int)
    out["age"] = np.where(out["age_censored"] == 1, AGE_CENSOR, np.minimum(raw_age, AGE_CENSOR))
    out["gender_male"] = (out["gender"] == "M").astype(int)
    out["is_emergency"] = out["admission_type"].isin(EMERGENCY_TYPES).astype(int)
    out["g_start"] = out["anchor_year_group"].str.slice(0, 4).astype(int)
    out["est_year"] = out["g_start"] + 1 + out["offset"]
    out["los_icu_h"] = (out["outtime"] - out["intime"]).dt.total_seconds() / 3600.0
    landmark = out["intime"] + pd.Timedelta(hours=24)
    died_early = out["deathtime"].notna() & (out["deathtime"] <= landmark)
    out["survived_icu_24h"] = ((out["outtime"] > landmark) & ~died_early).astype(int)
    death_date = out["deathtime"].dt.normalize().where(out["deathtime"].notna(),
                                                       pd.to_datetime(out["dod"]))
    days = (death_date - out["admittime"].dt.normalize()).dt.days
    out["mortality_30d"] = (death_date.notna() & (days <= 30)).astype(int)
    return out


def prior_history(conn, lookback_days: int) -> pd.DataFrame:
    """n_prior_adm and Charlson from admissions discharged before the index admission."""
    adm = query_df(conn, PRIOR_SQL, (lookback_days,))
    n_prior = adm.groupby("index_hadm").size().rename("n_prior_adm")
    codes = query_df(conn, PRIOR_CODES_SQL, (lookback_days,))
    cci = charlson_by_key(codes, "index_hadm")[["charlson"]].rename(
        columns={"charlson": "charlson_prior"})
    n_codes = codes.groupby("index_hadm").size().rename("n_prior_dx")
    icd10 = (codes["icd_version"] == 10).groupby(codes["index_hadm"]).mean().rename(
        "prior_icd10_frac")
    out = pd.concat([n_prior, cci, n_codes, icd10], axis=1).reset_index().rename(
        columns={"index_hadm": "hadm_id"})
    return out


def build_mimic_frame(
    lookback_days: int = FEATURES.lookback_days, cache: Optional[Path] = None, refresh: bool = False
) -> pd.DataFrame:
    """Full admission-level frame (all eras, all admissions); cached on disk."""
    cache = cache or CACHE_ROOT / f"mimic_frame_lb{lookback_days}.pkl"
    if cache.exists() and not refresh:
        logger.info("loading cached frame %s", cache)
        return pd.read_pickle(cache)
    conn = connect("MIMIC_DBNAME")
    try:
        base = _derive_basics(query_df(conn, BASE_SQL))
        base = base[base["age"] >= 18].reset_index(drop=True)
        hist = prior_history(conn, lookback_days)
        df = base.merge(hist, on="hadm_id", how="left")
        for col in ("n_prior_adm", "charlson_prior", "n_prior_dx"):
            df[col] = df[col].fillna(0).astype(int)
        df["prior_icd10_frac"] = df["prior_icd10_frac"].fillna(0.0)
        vit = _pivot(query_df(conn, VITALS_SQL), "stay_id")
        lab = _pivot(query_df(conn, LABS_SQL), "hadm_id")
        sofa = query_df(conn, SOFA_SQL)
        leaky = query_df(conn, LEAKY_DX_SQL)
        covid = query_df(conn, COVID_SQL)
    finally:
        conn.close()
    df = (df.merge(vit, on="stay_id", how="left").merge(lab, on="hadm_id", how="left")
            .merge(sofa, on="stay_id", how="left").merge(leaky, on="hadm_id", how="left"))
    df["n_diagnoses_all"] = df["n_diagnoses_all"].fillna(0).astype(int)
    df = df.merge(covid, on="hadm_id", how="left")
    df["covid_u071"] = df["covid_u071"].fillna(0).astype(int)
    for col in FEATURES.clip_ranges:
        if col not in df:
            df[col] = np.nan
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    logger.info("cached %d admissions to %s", len(df), cache)
    return df
