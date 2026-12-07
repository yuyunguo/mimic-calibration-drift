"""Era definitions (CAL / AYG / EST) and cohort restrictions (pre-registration Section 4)."""

from __future__ import annotations

import logging
from typing import Literal

import pandas as pd

from .config import ERAS

logger = logging.getLogger(__name__)

Design = Literal["CAL", "AYG", "EST"]
ERA_ORDER: tuple[str, ...] = (ERAS.train,) + ERAS.tests
ERA_WINDOWS: dict[str, tuple[int, int]] = {
    "2008 - 2010": (2008, 2010),
    "2011 - 2013": (2011, 2013),
    "2014 - 2016": (2014, 2016),
    "2017 - 2019": (2017, 2019),
    "2020 - 2022": (2020, 2022),
}


def _era_from_year(year: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=year.index, dtype="object")
    for label, (lo, hi) in ERA_WINDOWS.items():
        out[(year >= lo) & (year <= hi)] = label
    return out


def assign_era(df: pd.DataFrame, design: Design) -> pd.DataFrame:
    """Rows retained under ``design`` with an ``era`` column.

    - CAL: only admissions in the patient's anchor year, whose true calendar year is guaranteed to
      lie inside the anchor group window (primary).
    - AYG: all admissions, era = anchor-year group (v1 definition).
    - EST: all admissions, era from the estimated calendar year ``g_start + 1 + offset``.
    """
    if design == "CAL":
        out = df[df["offset"] == 0].copy()
        out["era"] = out["anchor_year_group"]
    elif design == "AYG":
        out = df.copy()
        out["era"] = out["anchor_year_group"]
    elif design == "EST":
        out = df.copy()
        out["era"] = _era_from_year(out["est_year"])
        out = out[out["era"].notna()].copy()
    else:
        raise ValueError(f"Unknown design: {design}")
    out = out[out["era"].isin(ERA_ORDER)].reset_index(drop=True)
    logger.info("design %s: %d admissions, %d patients", design, len(out),
                out["subject_id"].nunique())
    return out


def landmark_24h(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to admissions still alive and in the ICU 24 h after ICU admission (F2)."""
    return df[df["survived_icu_24h"] == 1].reset_index(drop=True)


def one_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    """Keep each patient's earliest eligible admission (sensitivity S3)."""
    idx = df.sort_values("admittime").groupby("subject_id", sort=False).head(1).index
    return df.loc[idx].sort_index().reset_index(drop=True)


def assert_no_patient_spans_eras(df: pd.DataFrame) -> None:
    """Independence check across eras (reported in the manuscript)."""
    n = df.groupby("subject_id")["era"].nunique()
    bad = int((n > 1).sum())
    if bad:
        raise AssertionError(f"{bad} patients appear in more than one era")


def describe_design(df: pd.DataFrame) -> pd.DataFrame:
    """Covariate-only description per era (no outcomes)."""
    g = df.groupby("era")
    out = pd.DataFrame({
        "admissions": g.size(),
        "patients": g["subject_id"].nunique(),
        "adm_per_patient": g.size() / g["subject_id"].nunique(),
        "age_mean": g["age"].mean(),
        "male_pct": 100 * g["gender_male"].mean(),
        "emergency_pct": 100 * g["is_emergency"].mean(),
        "any_prior_adm_pct": 100 * g["n_prior_adm"].apply(lambda s: (s > 0).mean()),
        "icu_24h_survivor_pct": 100 * g["survived_icu_24h"].mean(),
    })
    return out.reindex([e for e in ERA_ORDER if e in out.index])
