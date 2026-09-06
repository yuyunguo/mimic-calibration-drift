"""
Add bootstrap 95% CIs for calibration slope, intercept, and ECE.

Loads the saved model, re-queries MIMIC-IV, and updates
outputs/mimic_rigorous_results.csv with three new column pairs:
  cal_slope_ci_low / cal_slope_ci_high
  cal_intercept_ci_low / cal_intercept_ci_high
  ece_ci_low / ece_ci_high
"""

from __future__ import annotations
import os

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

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
ERA_ORDER = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
ERA_LABELS = {e: e.replace(" - ", "-") for e in ERA_ORDER}
N_BOOTSTRAP = 1000
RNG_SEED = 42


# ── Metric functions ─────────────────────────────────────────────────────────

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
    logit = np.log(np.clip(y_pred, eps, 1 - eps) / np.clip(1 - y_pred, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def bootstrap_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y_true))
    slopes, intercepts, eces = [], [], []
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            s, i = calibration_slope_intercept(y_true[idx], y_pred[idx])
            e = calc_ece(y_true[idx], y_pred[idx])
            slopes.append(s)
            intercepts.append(i)
            eces.append(e)
        except Exception:
            continue
    slopes = np.array(slopes)
    intercepts = np.array(intercepts)
    eces = np.array(eces)
    return {
        "cal_slope_ci_low": float(np.percentile(slopes, 2.5)),
        "cal_slope_ci_high": float(np.percentile(slopes, 97.5)),
        "cal_intercept_ci_low": float(np.percentile(intercepts, 2.5)),
        "cal_intercept_ci_high": float(np.percentile(intercepts, 97.5)),
        "ece_ci_low": float(np.percentile(eces, 2.5)),
        "ece_ci_high": float(np.percentile(eces, 97.5)),
    }


# ── Data loading ─────────────────────────────────────────────────────────────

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
    SELECT
        p.anchor_age        AS age,
        p.gender,
        p.anchor_year_group,
        a.admission_type,
        a.hospital_expire_flag,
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


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Loading MIMIC-IV cohort...")
    df = build_cohort()
    print(f"  {len(df):,} admissions loaded")

    # Reproduce exact train/internal-test split
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_era = train_df[FEATURE_COLS].values
    y_era = train_df["hospital_expire_flag"].values
    _, X_int, _, y_int = train_test_split(
        X_era, y_era, test_size=0.2, random_state=RNG_SEED, stratify=y_era
    )

    print("Loading saved model...")
    model = joblib.load(OUTPUTS / "mimic_model.pkl")

    # Verify model reproduces published internal AUROC (0.712)
    y_pred_int = model.predict_proba(X_int)[:, 1]
    auroc_check = roc_auc_score(y_int, y_pred_int)
    assert abs(auroc_check - 0.7123) < 0.001, f"Model mismatch: AUROC={auroc_check:.4f}"
    print(f"  Internal AUROC verified: {auroc_check:.4f}")

    # ── Bootstrap calibration CIs ─────────────────────────────────────────────
    results: list[dict] = []

    print("\nBootstrapping calibration CIs (1,000 iterations each era)...")

    # Internal test
    print("  2014-2016 (internal)...", end=" ", flush=True)
    cis = bootstrap_calibration(y_int, y_pred_int)
    results.append({"era": "2014-2016", **cis})
    s, i = calibration_slope_intercept(y_int, y_pred_int)
    e = calc_ece(y_int, y_pred_int)
    print(f"slope {s:.3f} [{cis['cal_slope_ci_low']:.3f}–{cis['cal_slope_ci_high']:.3f}]  "
          f"intercept {i:.3f} [{cis['cal_intercept_ci_low']:.3f}–{cis['cal_intercept_ci_high']:.3f}]  "
          f"ECE {e:.4f} [{cis['ece_ci_low']:.4f}–{cis['ece_ci_high']:.4f}]")

    # Temporal test sets
    for era in ERA_ORDER:
        if era == TRAIN_ERA:
            continue
        sub = df[df["anchor_year_group"] == era]
        X_test = sub[FEATURE_COLS].values
        y_test = sub["hospital_expire_flag"].values
        y_pred = model.predict_proba(X_test)[:, 1]

        label = ERA_LABELS[era]
        print(f"  {label} (temporal)...", end=" ", flush=True)
        cis = bootstrap_calibration(y_test, y_pred)
        results.append({"era": label, **cis})
        s, i = calibration_slope_intercept(y_test, y_pred)
        e = calc_ece(y_test, y_pred)
        print(f"slope {s:.3f} [{cis['cal_slope_ci_low']:.3f}–{cis['cal_slope_ci_high']:.3f}]  "
              f"intercept {i:.3f} [{cis['cal_intercept_ci_low']:.3f}–{cis['cal_intercept_ci_high']:.3f}]  "
              f"ECE {e:.4f} [{cis['ece_ci_low']:.4f}–{cis['ece_ci_high']:.4f}]")

    # ── Merge and save ────────────────────────────────────────────────────────
    cis_df = pd.DataFrame(results)
    existing = pd.read_csv(OUTPUTS / "mimic_rigorous_results.csv")
    merged = existing.merge(cis_df, on="era", how="left")

    out_path = OUTPUTS / "mimic_rigorous_results_with_cal_cis.csv"
    merged.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Print publication-ready table
    print("\n" + "=" * 90)
    print("CALIBRATION TABLE (for manuscript)")
    print("=" * 90)
    print(f"{'Era':<28} {'Slope':<22} {'Intercept':<24} {'ECE':<22}")
    print("-" * 90)
    for row in results:
        era = row["era"]
        existing_row = existing[existing["era"] == era].iloc[0]
        s = existing_row["cal_slope"]
        ic = existing_row["cal_intercept"]
        e = existing_row["ece"]
        print(
            f"{era:<28} "
            f"{s:.3f} [{row['cal_slope_ci_low']:.3f}–{row['cal_slope_ci_high']:.3f}]{'':<4}"
            f"{ic:+.3f} [{row['cal_intercept_ci_low']:+.3f}–{row['cal_intercept_ci_high']:+.3f}]{'':<2}"
            f"{e:.4f} [{row['ece_ci_low']:.4f}–{row['ece_ci_high']:.4f}]"
        )


if __name__ == "__main__":
    main()
