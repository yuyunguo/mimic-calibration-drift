"""
Contemporaneous recalibration: use 2017-2019 era as calibration set,
apply to 2020-2022. Demonstrates that periodic recalibration using a
recent cohort restores calibration.

Also runs temporal recalibration cascade:
  Train: 2014-2016
  Recal: 2017-2019 (first available post-training era)
  Eval: 2020-2022

Outputs: outputs/contemporaneous_recal.csv
"""

from __future__ import annotations
import os

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

warnings.filterwarnings("ignore")

DB_CONFIG = {
    "host": os.environ.get("MIMIC_DB_HOST", "localhost"),
    "port": 5432,
    "dbname": "mimiciv",
    "user": os.environ.get("MIMIC_DB_USER", "postgres"),
    "password": os.environ["MIMIC_DB_PASSWORD"],
}

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
FEATURE_COLS = ["age", "gender_male", "is_emergency", "n_diagnoses"]
TRAIN_ERA = "2014 - 2016"
RNG_SEED = 42


def build_cohort() -> pd.DataFrame:
    query = """
    WITH icu_first AS (
        SELECT ie.subject_id, ie.hadm_id,
               ROW_NUMBER() OVER (
                   PARTITION BY ie.subject_id, ie.hadm_id ORDER BY ie.intime
               ) AS icu_seq
        FROM mimic_icu.icustays ie
    ),
    dx_count AS (
        SELECT hadm_id, COUNT(*) AS n_diagnoses
        FROM mimic_hosp.diagnoses_icd
        GROUP BY hadm_id
    )
    SELECT p.anchor_age AS age, p.gender, p.anchor_year_group,
           a.admission_type, a.hospital_expire_flag,
           COALESCE(dx.n_diagnoses, 0) AS n_diagnoses
    FROM icu_first ie
    INNER JOIN mimic_core.admissions a  ON ie.hadm_id = a.hadm_id
    INNER JOIN mimic_core.patients   p  ON ie.subject_id = p.subject_id
    LEFT  JOIN dx_count              dx ON ie.hadm_id = dx.hadm_id
    WHERE ie.icu_seq = 1 AND p.anchor_age >= 18
    """
    conn = psycopg2.connect(**DB_CONFIG)
    df = pd.read_sql(query, conn)
    conn.close()
    df["gender_male"] = (df["gender"] == "M").astype(int)
    df["is_emergency"] = (
        df["admission_type"].str.lower().str.contains("emergency|urgent")
    ).astype(int)
    return df


def calc_ece(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(y_pred, bin_edges) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_pred[mask].mean())
    return ece


def calibration_slope_intercept(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    eps = 1e-10
    logit = np.log(np.clip(y_pred, eps, 1-eps) / np.clip(1-y_pred, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def platt_recalibrate(
    y_true_cal: np.ndarray, y_pred_cal: np.ndarray, y_pred_test: np.ndarray
) -> np.ndarray:
    """Platt scaling: fit sigmoid on calibration set, apply to test."""
    eps = 1e-10
    logit_cal = np.log(np.clip(y_pred_cal, eps, 1-eps) / np.clip(1-y_pred_cal, eps, 1))
    logit_test = np.log(np.clip(y_pred_test, eps, 1-eps) / np.clip(1-y_pred_test, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit_cal.reshape(-1, 1), y_true_cal)
    logit_recal = lr.coef_[0, 0] * logit_test + lr.intercept_[0]
    return 1 / (1 + np.exp(-logit_recal))


def summarise(label: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    s, i = calibration_slope_intercept(y_true, y_pred)
    return {
        "scenario": label,
        "n": len(y_true),
        "auroc": roc_auc_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, y_pred),
        "cal_slope": s,
        "cal_intercept": i,
        "ece": calc_ece(y_true, y_pred),
        "mean_pred": float(y_pred.mean()),
        "mean_obs": float(y_true.mean()),
    }


def main() -> None:
    print("Loading MIMIC-IV cohort...")
    df = build_cohort()
    print(f"  {len(df):,} admissions")

    # Reproduce exact split
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_era = train_df[FEATURE_COLS].values
    y_era = train_df["hospital_expire_flag"].values
    X_train, X_int, y_train, y_int = train_test_split(
        X_era, y_era, test_size=0.2, random_state=RNG_SEED, stratify=y_era
    )

    # Load saved RF model
    rf = joblib.load(OUTPUTS / "mimic_model.pkl")

    # Get era data
    sub_1719 = df[df["anchor_year_group"] == "2017 - 2019"]
    sub_2022 = df[df["anchor_year_group"] == "2020 - 2022"]

    X_1719 = sub_1719[FEATURE_COLS].values
    y_1719 = sub_1719["hospital_expire_flag"].values
    X_2022 = sub_2022[FEATURE_COLS].values
    y_2022 = sub_2022["hospital_expire_flag"].values

    y_pred_int   = rf.predict_proba(X_int)[:, 1]
    y_pred_1719  = rf.predict_proba(X_1719)[:, 1]
    y_pred_2022  = rf.predict_proba(X_2022)[:, 1]

    # Contemporaneous recalibration: fit on 2017-2019, evaluate on 2020-2022
    y_pred_2022_platt = platt_recalibrate(y_1719, y_pred_1719, y_pred_2022)

    rows = [
        summarise("Internal test (2014-2016, uncalibrated)", y_int, y_pred_int),
        summarise("2017-2019, uncalibrated", y_1719, y_pred_1719),
        summarise("2020-2022, uncalibrated", y_2022, y_pred_2022),
        summarise("2020-2022, Platt-recalibrated on 2017-2019", y_2022, y_pred_2022_platt),
    ]

    results_df = pd.DataFrame(rows)
    out_path = OUTPUTS / "contemporaneous_recal.csv"
    results_df.to_csv(out_path, index=False)

    print("\nContemporaneous recalibration results:")
    print(f"{'Scenario':<46} {'AUROC':<8} {'Slope':<8} {'Intercept':<12} {'ECE':<8}")
    print("-" * 84)
    for _, r in results_df.iterrows():
        print(
            f"{r['scenario']:<46} {r['auroc']:.3f}   {r['cal_slope']:.3f}   "
            f"{r['cal_intercept']:+.3f}       {r['ece']:.4f}"
        )

    print(f"\nSaved: {out_path}")

    # Key summary for manuscript
    raw = results_df[results_df["scenario"].str.contains("2020-2022, uncalib")].iloc[0]
    recal = results_df[results_df["scenario"].str.contains("Platt")].iloc[0]
    print("\n--- Key finding for manuscript ---")
    print(f"2020-2022 uncalibrated: slope={raw['cal_slope']:.3f}, ECE={raw['ece']:.4f}")
    print(f"2020-2022 recalibrated: slope={recal['cal_slope']:.3f}, ECE={recal['ece']:.4f}")
    slope_reduction = (raw['cal_slope'] - recal['cal_slope']) / abs(raw['cal_slope'] - 1) * 100
    ece_reduction = (raw['ece'] - recal['ece']) / raw['ece'] * 100
    print(f"Slope deviation reduction: {slope_reduction:.0f}%")
    print(f"ECE reduction: {ece_reduction:.0f}%")


if __name__ == "__main__":
    main()
