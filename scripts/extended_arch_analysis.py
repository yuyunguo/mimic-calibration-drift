"""
Extended architecture analysis — addresses reviewer concerns:
  1c: "Three architectures too few" — add XGBoost
  1b/1d/1e: "Uniform ECE unstable" — add adaptive (equal-quantile) ECE
  1b: "COVID-19 confound" — query COVID-19 patient count in 2020-2022

Outputs:
  outputs/extended_arch_results.csv   — RF, LR, GB, XGB × 5 eras, both ECE types
  outputs/covid19_count.csv           — COVID-19 patient counts in 2020-2022
"""

from __future__ import annotations
import warnings
from pathlib import Path
import os

import numpy as np
import pandas as pd
import psycopg2
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DB_CONFIG = {
    "host": os.environ.get("MIMIC_DB_HOST", "localhost"), "port": 5432, "dbname": "mimiciv",
    "user": os.environ.get("MIMIC_DB_USER", "postgres"), "password": os.environ["MIMIC_DB_PASSWORD"], "connect_timeout": 10,
}
OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
FEATURE_COLS = ["age", "gender_male", "is_emergency", "n_diagnoses"]
TRAIN_ERA = "2014 - 2016"
ERA_ORDER = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
ERA_LABELS = {e: e.replace(" - ", "-") for e in ERA_ORDER}
N_BOOT = 1000
SEED = 42


def build_cohort() -> pd.DataFrame:
    q = """
    WITH icu_first AS (
        SELECT ie.subject_id, ie.hadm_id,
               ROW_NUMBER() OVER (PARTITION BY ie.subject_id, ie.hadm_id ORDER BY ie.intime) AS icu_seq
        FROM mimic_icu.icustays ie
    ),
    dx_count AS (
        SELECT hadm_id, COUNT(*) AS n_diagnoses FROM mimic_hosp.diagnoses_icd GROUP BY hadm_id
    )
    SELECT p.anchor_age AS age, p.gender, p.anchor_year_group,
           a.admission_type, a.hospital_expire_flag,
           COALESCE(dx.n_diagnoses, 0) AS n_diagnoses
    FROM icu_first ie
    INNER JOIN mimic_core.admissions a ON ie.hadm_id = a.hadm_id
    INNER JOIN mimic_core.patients   p ON ie.subject_id = p.subject_id
    LEFT  JOIN dx_count             dx ON ie.hadm_id = dx.hadm_id
    WHERE ie.icu_seq = 1 AND p.anchor_age >= 18
    """
    conn = psycopg2.connect(**DB_CONFIG)
    df = pd.read_sql(q, conn)
    conn.close()
    df["gender_male"] = (df["gender"] == "M").astype(int)
    df["is_emergency"] = df["admission_type"].str.lower().str.contains("emergency|urgent").astype(int)
    return df


def covid19_count(conn) -> pd.DataFrame:
    """Count COVID-19 admissions (U07.1) in 2020-2022 era."""
    q = """
    WITH icu_first AS (
        SELECT ie.subject_id, ie.hadm_id,
               ROW_NUMBER() OVER (PARTITION BY ie.subject_id, ie.hadm_id ORDER BY ie.intime) AS icu_seq
        FROM mimic_icu.icustays ie
    ),
    covid_hadm AS (
        SELECT DISTINCT hadm_id FROM mimic_hosp.diagnoses_icd
        WHERE icd_code IN ('U071', 'U07.1')
    )
    SELECT
        COUNT(*) AS total_2020_2022,
        SUM(CASE WHEN c.hadm_id IS NOT NULL THEN 1 ELSE 0 END) AS covid_count,
        ROUND(100.0 * SUM(CASE WHEN c.hadm_id IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*), 1) AS covid_pct
    FROM icu_first ie
    INNER JOIN mimic_core.admissions a ON ie.hadm_id = a.hadm_id
    INNER JOIN mimic_core.patients   p ON ie.subject_id = p.subject_id
    LEFT  JOIN covid_hadm            c ON ie.hadm_id = c.hadm_id
    WHERE ie.icu_seq = 1 AND p.anchor_age >= 18 AND p.anchor_year_group = '2020 - 2022'
    """
    return pd.read_sql(q, conn)


def cal_slope(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    eps = 1e-10
    logit = np.log(np.clip(y_pred, eps, 1-eps) / np.clip(1-y_pred, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def ece_uniform(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(y_pred, edges) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(y_true[m].mean() - y_pred[m].mean())
    return ece


def ece_adaptive(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 10) -> float:
    """Equal-quantile (adaptive) ECE: each bin has equal number of samples."""
    order = np.argsort(y_pred)
    y_true_sorted = y_true[order]
    y_pred_sorted = y_pred[order]
    bin_size = len(y_pred) // n_bins
    ece = 0.0
    for b in range(n_bins):
        start = b * bin_size
        end = (b + 1) * bin_size if b < n_bins - 1 else len(y_pred)
        yt = y_true_sorted[start:end]
        yp = y_pred_sorted[start:end]
        if len(yt) > 0:
            ece += (len(yt) / len(y_pred)) * abs(yt.mean() - yp.mean())
    return ece


def bootstrap_slope_ci(y_true, y_pred, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    slopes = []
    idx_all = np.arange(len(y_true))
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=len(idx_all), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            s, _ = cal_slope(y_true[idx], y_pred[idx])
            slopes.append(s)
        except Exception:
            continue
    a = np.array(slopes)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


MODELS = {
    "Random Forest":       RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=100, random_state=SEED),
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=SEED),
    "XGBoost":             XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                         use_label_encoder=False, eval_metric="logloss",
                                         random_state=SEED, verbosity=0),
}


def main():
    print("Loading cohort...")
    df = build_cohort()
    print(f"  {len(df):,} admissions")

    # COVID-19 count
    print("\nQuerying COVID-19 patient count...")
    conn = psycopg2.connect(**DB_CONFIG)
    covid_df = covid19_count(conn)
    conn.close()
    print(f"  {covid_df.to_string(index=False)}")
    covid_df.to_csv(OUTPUTS / "covid19_count.csv", index=False)

    # Training split
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_all = train_df[FEATURE_COLS].values
    y_all = train_df["hospital_expire_flag"].values
    X_train, _, y_train, _ = train_test_split(X_all, y_all, test_size=0.2, random_state=SEED, stratify=y_all)

    era_data = {era: (df[df["anchor_year_group"] == era][FEATURE_COLS].values,
                       df[df["anchor_year_group"] == era]["hospital_expire_flag"].values)
                for era in ERA_ORDER}

    print("\nTraining models...")
    era_preds = {}
    for name, model in MODELS.items():
        print(f"  {name}...")
        model.fit(X_train, y_train)
        era_preds[name] = {}
        for era in ERA_ORDER:
            X_e, y_e = era_data[era]
            era_preds[name][era] = (y_e, model.predict_proba(X_e)[:, 1])

    print("\nComputing metrics (with bootstrap CIs)...")
    rows = []
    for name in MODELS:
        for era in ERA_ORDER:
            y_true, y_pred = era_preds[name][era]
            slope, intercept = cal_slope(y_true, y_pred)
            ci_lo, ci_hi = bootstrap_slope_ci(y_true, y_pred)
            auroc = roc_auc_score(y_true, y_pred)
            ece_u = ece_uniform(y_true, y_pred)
            ece_a = ece_adaptive(y_true, y_pred)
            rows.append({
                "model": name, "era": ERA_LABELS[era], "n": len(y_true),
                "auroc": auroc,
                "cal_slope": slope, "cal_slope_ci_lo": ci_lo, "cal_slope_ci_hi": ci_hi,
                "ci_excludes_1": int(ci_lo > 1.0 or ci_hi < 1.0),
                "cal_intercept": intercept,
                "ece_uniform": ece_u, "ece_adaptive": ece_a,
            })
            sig = "†" if ci_lo > 1.0 or ci_hi < 1.0 else " "
            print(f"  {name:<22} {ERA_LABELS[era]}: slope={slope:.3f}[{ci_lo:.3f}-{ci_hi:.3f}]{sig}"
                  f" ECE_u={ece_u:.4f} ECE_a={ece_a:.4f} AUROC={auroc:.3f}")

    results_df = pd.DataFrame(rows)
    out = OUTPUTS / "extended_arch_results.csv"
    results_df.to_csv(out, index=False)
    print(f"\nSaved: {out}")

    # Paired bootstrap: XGB vs RF, XGB vs GB in prospective eras
    print("\nPaired bootstrap (XGB comparisons)...")
    for test_era in ["2017 - 2019", "2020 - 2022"]:
        y_true = era_preds["Random Forest"][test_era][0]
        rng = np.random.default_rng(SEED)
        for (a, b) in [("XGBoost", "Random Forest"), ("XGBoost", "Gradient Boosting")]:
            ya = era_preds[a][test_era][1]
            yb = era_preds[b][test_era][1]
            diffs = []
            for _ in range(N_BOOT):
                idx = rng.choice(len(y_true), size=len(y_true), replace=True)
                if len(np.unique(y_true[idx])) < 2:
                    continue
                try:
                    sa, _ = cal_slope(y_true[idx], ya[idx])
                    sb, _ = cal_slope(y_true[idx], yb[idx])
                    diffs.append(sa - sb)
                except Exception:
                    continue
            d = np.array(diffs)
            print(f"  {ERA_LABELS[test_era]} | {a} - {b}: {d.mean():.3f} [{np.percentile(d,2.5):.3f}, {np.percentile(d,97.5):.3f}] P={((d>0).mean()):.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
