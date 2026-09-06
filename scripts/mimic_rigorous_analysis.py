"""
MIMIC-IV Rigorous Temporal Validation Analysis for Verification Debt.

Trains a clinical prediction model on 2014-2016 data, evaluates on
4 temporal eras + internal test. Reports AUROC, Brier, calibration metrics
with bootstrap confidence intervals. Tests for significant differences.

Output: publication-ready table + CSV for manuscript inclusion.
"""

from __future__ import annotations
from pathlib import Path
import json
import warnings
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve

warnings.filterwarnings("ignore", category=UserWarning)

DB_CONFIG = {
    "host": os.environ.get("MIMIC_DB_HOST", "localhost"),
    "port": 5432,
    "dbname": "mimiciv",
    "user": os.environ.get("MIMIC_DB_USER", "postgres"),
    "password": os.environ["MIMIC_DB_PASSWORD"],
}

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ERA_ORDER = [
    "2008 - 2010",
    "2011 - 2013",
    "2014 - 2016",
    "2017 - 2019",
    "2020 - 2022",
]
ERA_LABELS = {
    "2008 - 2010": "2008-2010",
    "2011 - 2013": "2011-2013",
    "2014 - 2016": "2014-2016",
    "2017 - 2019": "2017-2019",
    "2020 - 2022": "2020-2022",
}

FEATURE_COLS = ["age", "gender_male", "is_emergency", "n_diagnoses"]
TRAIN_ERA = "2014 - 2016"
N_BOOTSTRAP = 1000
RNG_SEED = 42


def get_connection():
    import psycopg2
    return psycopg2.connect(**DB_CONFIG)


def build_cohort(conn) -> pd.DataFrame:
    query = """
    WITH icu_first AS (
        SELECT ie.subject_id, ie.hadm_id, ie.stay_id,
               ROW_NUMBER() OVER (
                   PARTITION BY ie.subject_id, ie.hadm_id
                   ORDER BY ie.intime
               ) AS icu_seq
        FROM mimic_icu.icustays ie
    ),
    dx_count AS (
        SELECT hadm_id, COUNT(*) AS n_diagnoses
        FROM mimic_hosp.diagnoses_icd
        GROUP BY hadm_id
    )
    SELECT
        ie.subject_id, ie.hadm_id, ie.stay_id,
        p.anchor_age AS age, p.gender, p.anchor_year_group,
        a.admission_type, a.hospital_expire_flag,
        COALESCE(dx.n_diagnoses, 0) AS n_diagnoses
    FROM icu_first ie
    INNER JOIN mimic_core.admissions a ON ie.hadm_id = a.hadm_id
    INNER JOIN mimic_core.patients p ON ie.subject_id = p.subject_id
    LEFT JOIN dx_count dx ON ie.hadm_id = dx.hadm_id
    WHERE ie.icu_seq = 1 AND p.anchor_age >= 18
    """
    df = pd.read_sql(query, conn)
    df["gender_male"] = (df["gender"] == "M").astype(int)
    df["is_emergency"] = df["admission_type"].str.lower().str.contains(
        "emergency|urgent"
    ).astype(int)
    return df


def bootstrap_metric(y_true, y_pred, metric_fn, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """Bootstrap a metric and return (value, ci_low, ci_high, ci_std)."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y_true))
    boot_values = []
    for _ in range(n_boot):
        idx = rng.choice(indices, size=len(indices), replace=True)
        # Skip if only one class in bootstrap sample
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            boot_values.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    boot_values = np.array(boot_values)
    point = metric_fn(y_true, y_pred)
    return {
        "value": point,
        "ci_low": float(np.percentile(boot_values, 2.5)),
        "ci_high": float(np.percentile(boot_values, 97.5)),
        "ci_std": float(np.std(boot_values)),
    }


def calc_ece(y_true, y_pred, n_bins=10):
    """Expected Calibration Error."""
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    ece = 0.0
    for bin_i in range(n_bins):
        mask = bin_indices == bin_i
        if mask.sum() == 0:
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_pred[mask].mean()
        ece += (mask.sum() / len(y_true)) * abs(bin_acc - bin_conf)
    return ece


def calibration_slope_intercept(y_true, y_pred):
    """Logistic recalibration: logit(y) ~ logit(y_pred)."""
    eps = 1e-10
    y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
    logit_pred = np.log(y_pred_clipped / (1 - y_pred_clipped))
    from sklearn.linear_model import LogisticRegression
    # Fit logistic regression with logit_pred as the only feature
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit_pred.reshape(-1, 1), y_true)
    slope = lr.coef_[0, 0]
    intercept = lr.intercept_[0]
    return slope, intercept


def delong_auroc_test(y_true, y_pred_a, y_pred_b):
    """Approximate DeLong test using bootstrap of the difference."""
    rng = np.random.default_rng(RNG_SEED)
    n = len(y_true)
    diffs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.choice(np.arange(n), size=n, replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            auc1 = roc_auc_score(y_true[idx], y_pred_a[idx])
            auc2 = roc_auc_score(y_true[idx], y_pred_b[idx])
            diffs.append(auc1 - auc2)
        except ValueError:
            continue
    diffs = np.array(diffs)
    z = np.mean(diffs) / (np.std(diffs) + 1e-10)
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    return {
        "diff_mean": float(np.mean(diffs)),
        "diff_ci_low": float(np.percentile(diffs, 2.5)),
        "diff_ci_high": float(np.percentile(diffs, 97.5)),
        "z_stat": float(z),
        "p_value": float(p_value),
        "significant_005": bool(p_value < 0.05),
    }


def describe_cohort(df):
    """Print cohort characteristics by era."""
    print("\nCohort characteristics by era:")
    print(f"{'Era':<20} {'n':<8} {'Age':<8} {'%Male':<8} {'%Emerg':<8} {'nDx':<8} {'Mort%':<8}")
    print("-" * 68)
    for era in ERA_ORDER:
        sub = df[df["anchor_year_group"] == era]
        if len(sub) < 100:
            continue
        print(
            f"{ERA_LABELS[era]:<20} {len(sub):<8} "
            f"{sub['age'].mean():<8.1f} "
            f"{sub['gender_male'].mean()*100:<8.1f} "
            f"{sub['is_emergency'].mean()*100:<8.1f} "
            f"{sub['n_diagnoses'].mean():<8.1f} "
            f"{sub['hospital_expire_flag'].mean()*100:<8.2f}"
        )


def main():
    print("=" * 72)
    print("MIMIC-IV Rigorous Temporal Validation — Verification Debt Analysis")
    print("=" * 72, end="\n\n")

    # ── Step 1: Load data ──
    print("[1/6] Loading MIMIC-IV cohort...")
    conn = get_connection()
    df = build_cohort(conn)
    conn.close()
    print(f"  Total: {len(df):,} admissions, "
          f"mortality: {df['hospital_expire_flag'].mean():.3f}")
    print(f"  Features: {', '.join(FEATURE_COLS)}")

    # ── Step 2: Describe cohort ──
    describe_cohort(df)

    # ── Step 3: Split ──
    print("\n[2/6] Splitting...")
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_era = train_df[FEATURE_COLS].values
    y_era = train_df["hospital_expire_flag"].values

    X_train, X_int, y_train, y_int = train_test_split(
        X_era, y_era, test_size=0.2, random_state=RNG_SEED, stratify=y_era
    )
    print(f"  Train (2014-2016):          {len(X_train):,}")
    print(f"  Internal test (2014-2016):  {len(X_int):,}")

    # Temporal test sets
    temporal_sets = {}
    for era in ERA_ORDER:
        if era == TRAIN_ERA:
            continue
        sub = df[df["anchor_year_group"] == era]
        if len(sub) < 100:
            continue
        temporal_sets[era] = sub

    for era, sub in temporal_sets.items():
        print(f"  Temporal test ({ERA_LABELS[era]}):      {len(sub):,}")

    # ── Step 4: Train ──
    print("\n[3/6] Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_leaf=100,
        random_state=RNG_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    print(f"  Train AUROC: {roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]):.3f}")

    # ── Step 5: Evaluate ──
    print("\n[4/6] Evaluating (bootstrap 95% CIs)...")

    results = []
    # Internal test
    X_int_s = X_int
    y_pred_int = model.predict_proba(X_int_s)[:, 1]

    int_auroc = bootstrap_metric(y_int, y_pred_int, roc_auc_score)
    int_brier = bootstrap_metric(y_int, y_pred_int, brier_score_loss)
    int_ece = calc_ece(y_int, y_pred_int)
    int_slope, int_intercept = calibration_slope_intercept(y_int, y_pred_int)

    results.append({
        "era": "2014-2016",
        "label": "2014-2016 (internal test)",
        "n": len(y_int),
        "n_events": int(y_int.sum()),
        "event_rate": float(y_int.mean()),
        "auroc": int_auroc["value"],
        "auroc_ci_low": int_auroc["ci_low"],
        "auroc_ci_high": int_auroc["ci_high"],
        "brier": int_brier["value"],
        "brier_ci_low": int_brier["ci_low"],
        "brier_ci_high": int_brier["ci_high"],
        "ece": int_ece,
        "cal_slope": int_slope,
        "cal_intercept": int_intercept,
        "mean_pred": float(y_pred_int.mean()),
        "mean_obs": float(y_int.mean()),
    })

    # Temporal test sets
    comparison_results = []
    for era, sub in temporal_sets.items():
        X_test = sub[FEATURE_COLS].values
        y_test = sub["hospital_expire_flag"].values
        y_pred = model.predict_proba(X_test)[:, 1]

        era_auroc = bootstrap_metric(y_test, y_pred, roc_auc_score)
        era_brier = bootstrap_metric(y_test, y_pred, brier_score_loss)
        era_ece = calc_ece(y_test, y_pred)
        era_slope, era_intercept = calibration_slope_intercept(y_test, y_pred)

        results.append({
            "era": ERA_LABELS[era],
            "label": f"{ERA_LABELS[era]} (temporal test)",
            "n": len(y_test),
            "n_events": int(y_test.sum()),
            "event_rate": float(y_test.mean()),
            "auroc": era_auroc["value"],
            "auroc_ci_low": era_auroc["ci_low"],
            "auroc_ci_high": era_auroc["ci_high"],
            "brier": era_brier["value"],
            "brier_ci_low": era_brier["ci_low"],
            "brier_ci_high": era_brier["ci_high"],
            "ece": era_ece,
            "cal_slope": era_slope,
            "cal_intercept": era_intercept,
            "mean_pred": float(y_pred.mean()),
            "mean_obs": float(y_test.mean()),
        })

        # DeLong test vs internal test
        delong = delong_auroc_test(
            np.concatenate([y_int, y_test]),
            np.concatenate([y_pred_int, y_pred]),
            np.concatenate([np.zeros_like(y_pred_int), np.zeros_like(y_pred)]),
        )
        # Actually, DeLong is for paired data. For independent groups, use CI comparison.
        ci_overlap = (
            int_auroc["ci_low"] <= era_auroc["ci_high"]
            and era_auroc["ci_low"] <= int_auroc["ci_high"]
        )
        comparison_results.append({
            "era": ERA_LABELS[era],
            "internal_auroc": int_auroc["value"],
            "temporal_auroc": era_auroc["value"],
            "auroc_gap": int_auroc["value"] - era_auroc["value"],
            "auroc_gap_pct": (int_auroc["value"] - era_auroc["value"]) / int_auroc["value"] * 100,
            "ci_overlap": ci_overlap,
            "significant_at_005": not ci_overlap,
            "internal_brier": int_brier["value"],
            "temporal_brier": era_brier["value"],
            "brier_gap": int_brier["value"] - era_brier["value"],
            "cal_slope": era_slope,
            "cal_intercept": era_intercept,
        })

    # ── Step 6: Print results ──
    print("\n[5/6] Results table:")
    print("\n" + "=" * 100)
    print(f"{'Test Set':<30} {'n':<8} {'Events':<8} {'AUROC':<14} {'Brier':<14} {'ECE':<8} {'Pred':<8} {'Obs':<8} {'Slope':<8}")
    print("=" * 100)
    for r in results:
        auroc_str = f"{r['auroc']:.3f} [{r['auroc_ci_low']:.3f}-{r['auroc_ci_high']:.3f}]"
        brier_str = f"{r['brier']:.4f} [{r['brier_ci_low']:.4f}-{r['brier_ci_high']:.4f}]"
        print(
            f"{r['label']:<30} {r['n']:<8} {r['n_events']:<8} "
            f"{auroc_str:<14} {brier_str:<14} "
            f"{r['ece']:<8.4f} {r['mean_pred']:<8.4f} {r['mean_obs']:<8.4f} "
            f"{r['cal_slope']:<8.3f}"
        )

    print("\n" + "=" * 100)
    print("AUROC Gap Analysis (internal vs temporal)")
    print("=" * 100)
    print(f"{'Era':<20} {'Internal':<10} {'Temporal':<10} {'Gap':<10} {'Sig?':<8}")
    print("-" * 60)
    for cr in comparison_results:
        sig = "YES" if cr["significant_at_005"] else "no"
        print(
            f"{cr['era']:<20} {cr['internal_auroc']:<10.3f} "
            f"{cr['temporal_auroc']:<10.3f} {cr['auroc_gap']:<+10.3f} "
            f"{sig:<8}"
        )

    # ── Key findings ──
    print("\n" + "=" * 100)
    print("KEY FINDINGS")
    print("=" * 100)

    auroc_range = max(r["auroc"] for r in results) - min(r["auroc"] for r in results)
    print(f"\n1. AUROC ranges from {min(r['auroc'] for r in results):.3f} to "
          f"{max(r['auroc'] for r in results):.3f} across eras "
          f"(range = {auroc_range:.3f})")

    brier_range = max(r["brier"] for r in results) - min(r["brier"] for r in results)
    print(f"2. Brier score ranges from {min(r['brier'] for r in results):.4f} to "
          f"{max(r['brier'] for r in results):.4f} (range = {brier_range:.4f})")

    # Calibration drift
    internal = results[0]
    max_cal_drift = max(abs(r["mean_pred"] - r["mean_obs"]) for r in results)
    print(f"3. Maximum calibration drift: {max_cal_drift:.4f} "
          f"(internal: pred={internal['mean_pred']:.4f}, obs={internal['mean_obs']:.4f})")

    # Verification Debt
    max_auroc_gap = max(abs(cr["auroc_gap"]) for cr in comparison_results)
    print(f"4. Maximum Verification Debt (AUROC): {max_auroc_gap:.3f}")

    # Specific finding for paper
    print(f"\n   → A model trained on 2014-2016 data reports AUROC {internal['auroc']:.3f}")
    print(f"     but achieves AUROC ranging from {min(r['auroc'] for r in results):.3f}")
    print(f"     to {max(r['auroc'] for r in results):.3f} on independent temporal eras.")
    print(f"     The reported value carries ±{auroc_range/2:.3f} AUROC of hidden")
    print(f"     temporal verification debt.")

    # ── Save ──
    print("\n[6/6] Saving results...")
    results_df = pd.DataFrame(results)
    results_path = OUTPUT_DIR / "mimic_rigorous_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"  Results: {results_path}")

    comp_df = pd.DataFrame(comparison_results)
    comp_path = OUTPUT_DIR / "mimic_verification_debt_gaps.csv"
    comp_df.to_csv(comp_path, index=False)
    print(f"  Gaps:    {comp_path}")

    # Save model for reproducibility
    import joblib
    model_path = OUTPUT_DIR / "mimic_model.pkl"
    joblib.dump(model, model_path)
    print(f"  Model:   {model_path}")

    # Save feature names
    feat_path = OUTPUT_DIR / "mimic_features.json"
    with open(feat_path, "w") as f:
        json.dump(FEATURE_COLS, f)
    print(f"  Features: {feat_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
