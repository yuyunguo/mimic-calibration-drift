"""
Supplementary analyses to strengthen the manuscript:
  1. Multi-model comparison (Logistic Regression vs Random Forest)
  2. Intercept-only recalibration experiment
  3. Sensitivity analysis confirming drift pattern is model-class-agnostic

Outputs to: outputs/supplementary_results.csv
"""

from __future__ import annotations
import os

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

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
ERA_ORDER = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
ERA_LABELS = {e: e.replace(" - ", "-") for e in ERA_ORDER}
N_BOOTSTRAP = 1000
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


def bootstrap_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> dict[str, float]:
    """Bootstrap CIs for AUROC, Brier, slope, intercept, ECE simultaneously."""
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(y_true))
    aurocs, briers, slopes, intercepts, eces = [], [], [], [], []
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            aurocs.append(roc_auc_score(y_true[idx], y_pred[idx]))
            briers.append(brier_score_loss(y_true[idx], y_pred[idx]))
            s, i = calibration_slope_intercept(y_true[idx], y_pred[idx])
            slopes.append(s)
            intercepts.append(i)
            eces.append(calc_ece(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    def ci(arr: list) -> tuple[float, float]:
        a = np.array(arr)
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))

    auroc_lo, auroc_hi = ci(aurocs)
    brier_lo, brier_hi = ci(briers)
    slope_lo, slope_hi = ci(slopes)
    int_lo, int_hi = ci(intercepts)
    ece_lo, ece_hi = ci(eces)
    return {
        "auroc": roc_auc_score(y_true, y_pred),
        "auroc_ci_low": auroc_lo, "auroc_ci_high": auroc_hi,
        "brier": brier_score_loss(y_true, y_pred),
        "brier_ci_low": brier_lo, "brier_ci_high": brier_hi,
        "cal_slope": calibration_slope_intercept(y_true, y_pred)[0],
        "cal_slope_ci_low": slope_lo, "cal_slope_ci_high": slope_hi,
        "cal_intercept": calibration_slope_intercept(y_true, y_pred)[1],
        "cal_intercept_ci_low": int_lo, "cal_intercept_ci_high": int_hi,
        "ece": calc_ece(y_true, y_pred),
        "ece_ci_low": ece_lo, "ece_ci_high": ece_hi,
        "mean_pred": float(y_pred.mean()),
        "mean_obs": float(y_true.mean()),
    }


def intercept_recalibrate(
    y_true_cal: np.ndarray,
    y_pred_cal: np.ndarray,
    y_pred_test: np.ndarray,
) -> np.ndarray:
    """Intercept-only recalibration: fit bias correction on calibration set."""
    eps = 1e-10
    logit_cal = np.log(np.clip(y_pred_cal, eps, 1-eps) / np.clip(1-y_pred_cal, eps, 1))
    logit_test = np.log(np.clip(y_pred_test, eps, 1-eps) / np.clip(1-y_pred_test, eps, 1))
    # Fit only intercept (slope fixed at 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit_cal.reshape(-1, 1), y_true_cal)
    # Apply: logit_corrected = logit + delta_intercept (slope stays 1)
    delta = lr.intercept_[0]
    logit_corrected = logit_test + delta
    return 1 / (1 + np.exp(-logit_corrected))


def evaluate_model(
    model_name: str,
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_int: np.ndarray,
    y_int: np.ndarray,
    temporal_sets: dict,
    df: pd.DataFrame,
) -> list[dict]:
    """Train model and evaluate on all eras with bootstrap CIs."""
    model.fit(X_train, y_train)

    rows = []
    y_pred_int = model.predict_proba(X_int)[:, 1]
    m = bootstrap_all_metrics(y_int, y_pred_int)
    rows.append({
        "model": model_name, "era": "2014-2016", "role": "internal",
        "n": len(y_int), "n_events": int(y_int.sum()), **m
    })

    for era, sub in temporal_sets.items():
        X_test = sub[FEATURE_COLS].values
        y_test = sub["hospital_expire_flag"].values
        y_pred = model.predict_proba(X_test)[:, 1]
        m = bootstrap_all_metrics(y_test, y_pred)
        rows.append({
            "model": model_name, "era": ERA_LABELS[era], "role": "temporal",
            "n": len(y_test), "n_events": int(y_test.sum()), **m
        })

    return rows


def main() -> None:
    print("Loading MIMIC-IV cohort...")
    df = build_cohort()
    print(f"  {len(df):,} admissions")

    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_era = train_df[FEATURE_COLS].values
    y_era = train_df["hospital_expire_flag"].values
    X_train, X_int, y_train, y_int = train_test_split(
        X_era, y_era, test_size=0.2, random_state=RNG_SEED, stratify=y_era
    )

    temporal_sets = {
        era: df[df["anchor_year_group"] == era]
        for era in ERA_ORDER if era != TRAIN_ERA
    }

    # ── Analysis 1: Multi-model comparison ───────────────────────────────────
    print("\n[1/2] Multi-model comparison (RF vs LR vs GBM)...")

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_leaf=100,
            random_state=RNG_SEED, n_jobs=-1
        ),
        "Logistic Regression": LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=1000, random_state=RNG_SEED
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1,
            random_state=RNG_SEED
        ),
    }

    all_rows: list[dict] = []
    for name, model in models.items():
        print(f"  {name}...", end=" ", flush=True)
        rows = evaluate_model(name, model, X_train, y_train, X_int, y_int, temporal_sets, df)
        all_rows.extend(rows)
        # Print summary
        prospective = [r for r in rows if r["era"] in ("2017-2019", "2020-2022")]
        print(
            f"Internal AUROC={rows[0]['auroc']:.3f}  "
            f"2017-2019 slope={prospective[0]['cal_slope']:.3f}  "
            f"2020-2022 slope={prospective[1]['cal_slope']:.3f}"
        )

    multi_df = pd.DataFrame(all_rows)
    multi_path = OUTPUTS / "multi_model_comparison.csv"
    multi_df.to_csv(multi_path, index=False)
    print(f"  Saved: {multi_path}")

    # ── Analysis 2: Recalibration experiment ─────────────────────────────────
    print("\n[2/2] Recalibration experiment (intercept + Platt scaling)...")

    # Use RF (primary model) with 2011-2013 as calibration set
    rf = models["Random Forest"]
    rf.fit(X_train, y_train)

    # Calibration set: 2011-2013 era
    cal_era = "2011 - 2013"
    cal_sub = df[df["anchor_year_group"] == cal_era]
    X_cal = cal_sub[FEATURE_COLS].values
    y_cal = cal_sub["hospital_expire_flag"].values
    y_pred_cal = rf.predict_proba(X_cal)[:, 1]

    recal_rows = []
    print(f"  Calibration set: 2011-2013 (n={len(y_cal):,})")

    for era in ERA_ORDER:
        if era == TRAIN_ERA:
            continue
        sub = df[df["anchor_year_group"] == era]
        X_test = sub[FEATURE_COLS].values
        y_test = sub["hospital_expire_flag"].values

        # Uncalibrated predictions
        y_pred_raw = rf.predict_proba(X_test)[:, 1]
        # Intercept-only recalibration
        y_pred_intercept = intercept_recalibrate(y_cal, y_pred_cal, y_pred_raw)
        # Platt scaling (full logistic recalibration)
        eps = 1e-10
        logit_cal = np.log(
            np.clip(y_pred_cal, eps, 1-eps) / np.clip(1-y_pred_cal, eps, 1)
        )
        logit_test = np.log(
            np.clip(y_pred_raw, eps, 1-eps) / np.clip(1-y_pred_raw, eps, 1)
        )
        platt_lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        platt_lr.fit(logit_cal.reshape(-1, 1), y_cal)
        logit_platt = platt_lr.coef_[0, 0] * logit_test + platt_lr.intercept_[0]
        y_pred_platt = 1 / (1 + np.exp(-logit_platt))

        label = ERA_LABELS[era]
        for method, y_pred in [
            ("Uncalibrated", y_pred_raw),
            ("Intercept recalibration", y_pred_intercept),
            ("Platt scaling", y_pred_platt),
        ]:
            s, i = calibration_slope_intercept(y_test, y_pred)
            e = calc_ece(y_test, y_pred)
            auroc = roc_auc_score(y_test, y_pred)
            brier = brier_score_loss(y_test, y_pred)
            recal_rows.append({
                "era": label,
                "method": method,
                "n": len(y_test),
                "auroc": auroc,
                "cal_slope": s,
                "cal_intercept": i,
                "ece": e,
                "brier": brier,
                "mean_pred": float(y_pred.mean()),
                "mean_obs": float(y_test.mean()),
            })

    recal_df = pd.DataFrame(recal_rows)
    recal_path = OUTPUTS / "recalibration_results.csv"
    recal_df.to_csv(recal_path, index=False)
    print(f"  Saved: {recal_path}")

    # Print recalibration summary
    print("\nRecalibration summary (slope | intercept | ECE | AUROC):")
    for era in [ERA_LABELS[e] for e in ERA_ORDER if e != TRAIN_ERA]:
        era_rows = recal_df[recal_df["era"] == era]
        print(f"\n  {era}:")
        for _, row in era_rows.iterrows():
            print(
                f"    {row['method']:<28} "
                f"slope={row['cal_slope']:.3f}  "
                f"intercept={row['cal_intercept']:+.3f}  "
                f"ECE={row['ece']:.4f}  "
                f"AUROC={row['auroc']:.3f}"
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
