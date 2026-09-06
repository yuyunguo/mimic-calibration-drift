"""
Option A — Architecture Robustness Analysis

Four analyses needed to deepen the architecture-as-central-claim story:

  1. Contemporaneous Platt recalibration for all 3 architectures
     (RF, LR, GB) on the 2017-2019 → 2020-2022 transition.
     Question: does recalibration close the gap between architectures?

  2. All consecutive era transitions for all 3 architectures.
     Recalibration source → test target:
       (2008-2010 → 2011-2013)
       (2011-2013 → 2017-2019)
       (2014-2016 → 2017-2019)   [closest to deployment scenario]
       (2017-2019 → 2020-2022)   [primary]
     Shows whether recalibration effectiveness scales with drift magnitude.

  3. Covariate shift analysis.
     Per-era: outcome prevalence, mean±SD of age, n_diagnoses, emergency%.
     Provides mechanistic evidence that population-level shift drives drift.

  4. Between-architecture bootstrap test.
     Is RF calibration slope significantly > GB slope in 2017-2019 and 2020-2022?
     Bootstrap difference distribution: (RF_slope − GB_slope) per resample.

Outputs:
  outputs/option_a_arch_recal.csv         — analyses 1 + 2
  outputs/option_a_covariate_shift.csv    — analysis 3
  outputs/option_a_arch_comparison.csv    — analysis 4
"""

from __future__ import annotations
import os

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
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
    "connect_timeout": 10,
}

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
FEATURE_COLS = ["age", "gender_male", "is_emergency", "n_diagnoses"]
TRAIN_ERA = "2014 - 2016"
ERA_ORDER = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
ERA_LABELS = {e: e.replace(" - ", "-") for e in ERA_ORDER}
N_BOOTSTRAP = 1000
RNG_SEED = 42


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def calibration_slope_intercept(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    eps = 1e-10
    logit = np.log(np.clip(y_pred, eps, 1 - eps) / np.clip(1 - y_pred, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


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


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    s, i = calibration_slope_intercept(y_true, y_pred)
    return {
        "auroc": roc_auc_score(y_true, y_pred),
        "brier": brier_score_loss(y_true, y_pred),
        "cal_slope": s,
        "cal_intercept": i,
        "ece": calc_ece(y_true, y_pred),
        "mean_pred": float(y_pred.mean()),
        "mean_obs": float(y_true.mean()),
    }


def bootstrap_slope(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = RNG_SEED
) -> tuple[float, float]:
    """Returns (ci_low, ci_high) for calibration slope."""
    rng = np.random.default_rng(seed)
    slopes = []
    idx_all = np.arange(len(y_true))
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            s, _ = calibration_slope_intercept(y_true[idx], y_pred[idx])
            slopes.append(s)
        except Exception:
            continue
    a = np.array(slopes)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# ---------------------------------------------------------------------------
# Recalibration
# ---------------------------------------------------------------------------

def platt_recalibrate(
    y_true_cal: np.ndarray, y_pred_cal: np.ndarray, y_pred_test: np.ndarray
) -> np.ndarray:
    eps = 1e-10
    logit_cal = np.log(np.clip(y_pred_cal, eps, 1-eps) / np.clip(1-y_pred_cal, eps, 1))
    logit_test = np.log(np.clip(y_pred_test, eps, 1-eps) / np.clip(1-y_pred_test, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit_cal.reshape(-1, 1), y_true_cal)
    logit_recal = lr.coef_[0, 0] * logit_test + lr.intercept_[0]
    return 1 / (1 + np.exp(-logit_recal))


# ---------------------------------------------------------------------------
# Analysis 1 + 2: Architecture × transition recalibration
# ---------------------------------------------------------------------------

def run_arch_recal(
    models: dict,
    era_preds: dict,  # {model_name: {era: (y_true, y_pred)}}
    transitions: list[tuple[str, str]],  # [(cal_era, test_era), ...]
) -> list[dict]:
    rows = []
    for model_name in models:
        for cal_era, test_era in transitions:
            y_true_cal, y_pred_cal = era_preds[model_name][cal_era]
            y_true_test, y_pred_test = era_preds[model_name][test_era]

            # Uncalibrated baseline for this test era
            m_raw = point_metrics(y_true_test, y_pred_test)
            rows.append({
                "model": model_name,
                "cal_era": ERA_LABELS[cal_era],
                "test_era": ERA_LABELS[test_era],
                "method": "Uncalibrated",
                "n_cal": len(y_true_cal),
                "n_test": len(y_true_test),
                **m_raw,
            })

            # Platt scaling
            y_pred_recal = platt_recalibrate(y_true_cal, y_pred_cal, y_pred_test)
            m_recal = point_metrics(y_true_test, y_pred_recal)
            rows.append({
                "model": model_name,
                "cal_era": ERA_LABELS[cal_era],
                "test_era": ERA_LABELS[test_era],
                "method": "Platt",
                "n_cal": len(y_true_cal),
                "n_test": len(y_true_test),
                **m_recal,
            })

    return rows


# ---------------------------------------------------------------------------
# Analysis 3: Covariate shift
# ---------------------------------------------------------------------------

def run_covariate_shift(df: pd.DataFrame) -> list[dict]:
    rows = []
    for era in ERA_ORDER:
        sub = df[df["anchor_year_group"] == era]
        row = {
            "era": ERA_LABELS[era],
            "n": len(sub),
            "mortality_rate": float(sub["hospital_expire_flag"].mean()),
            "age_mean": float(sub["age"].mean()),
            "age_sd": float(sub["age"].std()),
            "emergency_pct": float(sub["is_emergency"].mean()),
            "n_diagnoses_mean": float(sub["n_diagnoses"].mean()),
            "n_diagnoses_sd": float(sub["n_diagnoses"].std()),
            "male_pct": float(sub["gender_male"].mean()),
        }
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Analysis 4: Between-architecture bootstrap test
# ---------------------------------------------------------------------------

def run_arch_comparison(
    era_preds: dict,  # {model_name: {era: (y_true, y_pred)}}
    test_eras: list[str],
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> list[dict]:
    """Bootstrap test: is RF slope significantly > GB slope?"""
    rows = []
    rng = np.random.default_rng(seed)

    for test_era in test_eras:
        y_true_rf, y_pred_rf = era_preds["Random Forest"][test_era]
        y_true_gb, y_pred_gb = era_preds["Gradient Boosting"][test_era]
        y_true_lr, y_pred_lr = era_preds["Logistic Regression"][test_era]

        assert np.array_equal(y_true_rf, y_true_gb), "Era data mismatch"

        y_true = y_true_rf
        n = len(y_true)
        idx_all = np.arange(n)

        diff_rf_gb, diff_rf_lr = [], []
        for _ in range(n_boot):
            idx = rng.choice(idx_all, size=n, replace=True)
            if len(np.unique(y_true[idx])) < 2:
                continue
            try:
                s_rf, _ = calibration_slope_intercept(y_true[idx], y_pred_rf[idx])
                s_gb, _ = calibration_slope_intercept(y_true[idx], y_pred_gb[idx])
                s_lr, _ = calibration_slope_intercept(y_true[idx], y_pred_lr[idx])
                diff_rf_gb.append(s_rf - s_gb)
                diff_rf_lr.append(s_rf - s_lr)
            except Exception:
                continue

        d_rf_gb = np.array(diff_rf_gb)
        d_rf_lr = np.array(diff_rf_lr)

        # Point estimates
        s_rf_pt, _ = calibration_slope_intercept(y_true, y_pred_rf)
        s_gb_pt, _ = calibration_slope_intercept(y_true, y_pred_gb)
        s_lr_pt, _ = calibration_slope_intercept(y_true, y_pred_lr)

        rows.append({
            "test_era": ERA_LABELS[test_era],
            "slope_rf": s_rf_pt,
            "slope_lr": s_lr_pt,
            "slope_gb": s_gb_pt,
            # RF vs GB
            "rf_minus_gb_mean": float(d_rf_gb.mean()),
            "rf_minus_gb_ci_low": float(np.percentile(d_rf_gb, 2.5)),
            "rf_minus_gb_ci_high": float(np.percentile(d_rf_gb, 97.5)),
            "rf_minus_gb_p_gt0": float((d_rf_gb > 0).mean()),  # P(RF slope > GB slope)
            # RF vs LR
            "rf_minus_lr_mean": float(d_rf_lr.mean()),
            "rf_minus_lr_ci_low": float(np.percentile(d_rf_lr, 2.5)),
            "rf_minus_lr_ci_high": float(np.percentile(d_rf_lr, 97.5)),
            "rf_minus_lr_p_gt0": float((d_rf_lr > 0).mean()),
        })

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TRANSITIONS = [
    ("2008 - 2010", "2011 - 2013"),
    ("2011 - 2013", "2017 - 2019"),
    ("2014 - 2016", "2017 - 2019"),
    ("2017 - 2019", "2020 - 2022"),
]

COMPARISON_ERAS = ["2017 - 2019", "2020 - 2022"]

MODELS = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100, max_depth=5, min_samples_leaf=100, random_state=RNG_SEED
    ),
    "Logistic Regression": LogisticRegression(
        C=1.0, max_iter=1000, random_state=RNG_SEED
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=RNG_SEED
    ),
}


def main() -> None:
    print("Loading MIMIC-IV cohort...")
    df = build_cohort()
    print(f"  {len(df):,} admissions")

    # Training split
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_era = train_df[FEATURE_COLS].values
    y_era = train_df["hospital_expire_flag"].values
    X_train, X_int, y_train, y_int = train_test_split(
        X_era, y_era, test_size=0.2, random_state=RNG_SEED, stratify=y_era
    )

    # Era subsets
    era_data = {}
    for era in ERA_ORDER:
        sub = df[df["anchor_year_group"] == era]
        era_data[era] = (
            sub[FEATURE_COLS].values,
            sub["hospital_expire_flag"].values,
        )

    # Train all models and collect predictions per era
    print("\nTraining models...")
    era_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for model_name, model in MODELS.items():
        print(f"  {model_name}...")
        model.fit(X_train, y_train)
        era_preds[model_name] = {}
        for era in ERA_ORDER:
            X_era_test, y_era_test = era_data[era]
            y_pred = model.predict_proba(X_era_test)[:, 1]
            era_preds[model_name][era] = (y_era_test, y_pred)

    # Analysis 1+2: Architecture × transition recalibration
    print("\nRunning architecture × transition recalibration...")
    arch_recal_rows = run_arch_recal(MODELS, era_preds, TRANSITIONS)
    arch_recal_df = pd.DataFrame(arch_recal_rows)
    out1 = OUTPUTS / "option_a_arch_recal.csv"
    arch_recal_df.to_csv(out1, index=False)
    print(f"  Saved: {out1}")

    # Analysis 3: Covariate shift
    print("\nRunning covariate shift analysis...")
    covar_rows = run_covariate_shift(df)
    covar_df = pd.DataFrame(covar_rows)
    out2 = OUTPUTS / "option_a_covariate_shift.csv"
    covar_df.to_csv(out2, index=False)
    print(f"  Saved: {out2}")

    # Analysis 4: Between-architecture bootstrap test
    print("\nRunning between-architecture bootstrap test (n_boot=1000)...")
    arch_comp_rows = run_arch_comparison(era_preds, COMPARISON_ERAS)
    arch_comp_df = pd.DataFrame(arch_comp_rows)
    out3 = OUTPUTS / "option_a_arch_comparison.csv"
    arch_comp_df.to_csv(out3, index=False)
    print(f"  Saved: {out3}")

    # Summary prints
    print("\n" + "=" * 70)
    print("ARCHITECTURE × TRANSITION RECALIBRATION (primary 2017-2019 → 2020-2022)")
    print("=" * 70)
    primary = arch_recal_df[
        (arch_recal_df["cal_era"] == "2017-2019") &
        (arch_recal_df["test_era"] == "2020-2022")
    ]
    print(primary[["model", "method", "cal_slope", "cal_intercept", "ece", "auroc"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("COVARIATE SHIFT ACROSS ERAS")
    print("=" * 70)
    print(covar_df[["era", "n", "mortality_rate", "age_mean", "emergency_pct", "n_diagnoses_mean"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("BETWEEN-ARCHITECTURE BOOTSTRAP TEST")
    print("=" * 70)
    print(arch_comp_df[["test_era", "slope_rf", "slope_lr", "slope_gb",
                         "rf_minus_gb_mean", "rf_minus_gb_ci_low", "rf_minus_gb_ci_high",
                         "rf_minus_gb_p_gt0"]].to_string(index=False))


if __name__ == "__main__":
    main()
