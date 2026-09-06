"""
Depth-matched sensitivity analysis — addresses Reviewer Major Concern 1.

The original architecture comparison used unequal tree depths:
  RF:  max_depth=5
  GB:  max_depth=3

This confounds "architecture" with "hyperparameter configuration." Shallower
GB trees independently produce more conservative probability estimates,
providing an alternative explanation for GB's calibration advantage.

This script runs four models in the prospective eras to test whether the
architecture effect persists after depth is controlled:

  RF_d3:  RandomForest  max_depth=3   (matches GB's original depth)
  RF_d5:  RandomForest  max_depth=5   (original RF — baseline)
  GB_d3:  GradientBoosting max_depth=3 (original GB — baseline)
  GB_d5:  GradientBoosting max_depth=5 (matches RF's original depth)

If RF_d3 still shows substantially higher calibration slope than GB_d3,
the architecture effect is genuine and not explained by depth alone.
If GB_d5 shows much worse calibration than GB_d3, depth is the driver.

All other hyperparameters held constant. Same training split (2014-2016,
80/20 stratified, random_state=42) and feature set (4 basic features).

Outputs: analysis/outputs/depth_matched_sensitivity.csv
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
from sklearn.metrics import roc_auc_score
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

# Models: 2×2 depth grid for RF and GB, plus LR reference
MODELS = {
    "RF_d5 (original)": RandomForestClassifier(
        n_estimators=100, max_depth=5, min_samples_leaf=100, random_state=RNG_SEED
    ),
    "RF_d3 (depth-matched)": RandomForestClassifier(
        n_estimators=100, max_depth=3, min_samples_leaf=100, random_state=RNG_SEED
    ),
    "GB_d3 (original)": GradientBoostingClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=RNG_SEED
    ),
    "GB_d5 (depth-matched)": GradientBoostingClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=RNG_SEED
    ),
    "LR (reference)": LogisticRegression(
        C=1.0, max_iter=1000, random_state=RNG_SEED
    ),
}

# Focus on prospective eras — where the architecture claim is made
EVAL_ERAS = ["2008 - 2010", "2011 - 2013", "2017 - 2019", "2020 - 2022"]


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


def calibration_slope_intercept(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[float, float]:
    eps = 1e-10
    logit = np.log(np.clip(y_pred, eps, 1 - eps) / np.clip(1 - y_pred, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def bootstrap_slope_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> tuple[float, float]:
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


def paired_bootstrap_diff(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = RNG_SEED,
) -> tuple[float, float, float]:
    """Bootstrap RF-GB slope difference. Returns (mean_diff, ci_lo, ci_hi)."""
    rng = np.random.default_rng(seed)
    diffs = []
    idx_all = np.arange(len(y_true))
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            s_a, _ = calibration_slope_intercept(y_true[idx], y_pred_a[idx])
            s_b, _ = calibration_slope_intercept(y_true[idx], y_pred_b[idx])
            diffs.append(s_a - s_b)
        except Exception:
            continue
    d = np.array(diffs)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main() -> None:
    print("Loading MIMIC-IV cohort...")
    df = build_cohort()
    print(f"  {len(df):,} admissions loaded")

    # Training split (identical to main analysis)
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_train_all = train_df[FEATURE_COLS].values
    y_train_all = train_df["hospital_expire_flag"].values
    X_train, _X_int, y_train, _y_int = train_test_split(
        X_train_all, y_train_all, test_size=0.2, random_state=RNG_SEED, stratify=y_train_all
    )
    print(f"  Training: n={len(X_train)}, events={y_train.sum()}")

    # Era subsets
    era_data = {}
    for era in ERA_ORDER:
        sub = df[df["anchor_year_group"] == era]
        era_data[era] = (sub[FEATURE_COLS].values, sub["hospital_expire_flag"].values)

    # Train all models
    print("\nTraining models...")
    era_preds: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for name, model in MODELS.items():
        print(f"  {name} ...")
        model.fit(X_train, y_train)
        era_preds[name] = {}
        for era in ERA_ORDER:
            X_e, y_e = era_data[era]
            era_preds[name][era] = (y_e, model.predict_proba(X_e)[:, 1])

    # Compute metrics per model × era
    rows = []
    print("\nComputing metrics...")
    for name in MODELS:
        for era in EVAL_ERAS:
            y_true, y_pred = era_preds[name][era]
            slope, intercept = calibration_slope_intercept(y_true, y_pred)
            ci_lo, ci_hi = bootstrap_slope_ci(y_true, y_pred)
            auroc = roc_auc_score(y_true, y_pred)
            rows.append({
                "model": name,
                "era": ERA_LABELS[era],
                "n": len(y_true),
                "cal_slope": slope,
                "cal_slope_ci_lo": ci_lo,
                "cal_slope_ci_hi": ci_hi,
                "ci_excludes_1": int(ci_lo > 1.0 or ci_hi < 1.0),
                "auroc": auroc,
            })
            print(f"    {name} | {ERA_LABELS[era]}: slope={slope:.3f} [{ci_lo:.3f}-{ci_hi:.3f}]"
                  f"{'†' if ci_lo > 1.0 or ci_hi < 1.0 else ' '} | AUROC={auroc:.3f}")

    results_df = pd.DataFrame(rows)

    # Paired bootstrap differences in prospective eras (RF_d5 vs GB_d3, RF_d3 vs GB_d3)
    print("\nPaired bootstrap differences in prospective eras...")
    diff_rows = []
    for era in ["2017 - 2019", "2020 - 2022"]:
        y_true = era_preds["RF_d5 (original)"][era][0]
        comparisons = [
            ("RF_d5 (original)",    "GB_d3 (original)",    "RF_d5 vs GB_d3 (original comparison)"),
            ("RF_d3 (depth-matched)", "GB_d3 (original)",  "RF_d3 vs GB_d3 (RF at GB depth)"),
            ("RF_d5 (original)",    "GB_d5 (depth-matched)", "RF_d5 vs GB_d5 (GB at RF depth)"),
            ("RF_d3 (depth-matched)", "GB_d5 (depth-matched)", "RF_d3 vs GB_d5 (both at d3/d5 swapped)"),
        ]
        for model_a, model_b, label in comparisons:
            y_a = era_preds[model_a][era][1]
            y_b = era_preds[model_b][era][1]
            mean_d, ci_lo, ci_hi = paired_bootstrap_diff(y_true, y_a, y_b)
            p_gt0 = float(np.mean(
                [era_preds[model_a][era][1][i] for i in range(len(y_true))]
            ) > 0)  # placeholder — computed properly below
            # Recompute properly
            rng = np.random.default_rng(RNG_SEED)
            diffs = []
            idx_all = np.arange(len(y_true))
            for _ in range(N_BOOTSTRAP):
                idx = rng.choice(idx_all, size=len(idx_all), replace=True)
                if len(np.unique(y_true[idx])) < 2:
                    continue
                try:
                    s_a, _ = calibration_slope_intercept(y_true[idx], y_a[idx])
                    s_b, _ = calibration_slope_intercept(y_true[idx], y_b[idx])
                    diffs.append(s_a - s_b)
                except Exception:
                    continue
            d = np.array(diffs)
            diff_rows.append({
                "era": ERA_LABELS[era],
                "comparison": label,
                "model_a": model_a,
                "model_b": model_b,
                "mean_diff": float(d.mean()),
                "ci_lo": float(np.percentile(d, 2.5)),
                "ci_hi": float(np.percentile(d, 97.5)),
                "p_a_gt_b": float((d > 0).mean()),
            })
            print(f"  {ERA_LABELS[era]} | {label}: diff={d.mean():.3f} [{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}] P={((d>0).mean()):.3f}")

    diff_df = pd.DataFrame(diff_rows)

    # Save
    out1 = OUTPUTS / "depth_matched_sensitivity.csv"
    out2 = OUTPUTS / "depth_matched_sensitivity_diffs.csv"
    results_df.to_csv(out1, index=False)
    diff_df.to_csv(out2, index=False)
    print(f"\nSaved: {out1}")
    print(f"Saved: {out2}")

    # Summary
    print("\n" + "=" * 75)
    print("DEPTH-MATCHED SENSITIVITY: Calibration slopes in prospective eras")
    print("=" * 75)
    prosp = results_df[results_df["era"].isin(["2017-2019", "2020-2022"])]
    print(prosp[["model", "era", "cal_slope", "cal_slope_ci_lo",
                 "cal_slope_ci_hi", "ci_excludes_1", "auroc"]].to_string(index=False))

    print("\n" + "=" * 75)
    print("PAIRED DIFFERENCES: A positive value means model_a drifts more")
    print("=" * 75)
    print(diff_df[["era", "comparison", "mean_diff", "ci_lo", "ci_hi",
                   "p_a_gt_b"]].to_string(index=False))


if __name__ == "__main__":
    main()
