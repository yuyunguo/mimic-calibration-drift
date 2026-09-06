"""
eICU architecture replication analysis.

Tests whether the GB > RF calibration robustness finding from MIMIC-IV
replicates in the eICU Collaborative Research Database (208 US hospitals).

Two independent analyses:

  Analysis 1 — Within-eICU temporal split
    Train: eICU 2014 cohort (80/20 internal split)
    Test:  eICU 2015 cohort
    Question: does GB maintain better calibration than RF under 1-year shift?

  Analysis 2 — Cross-dataset transfer
    Train: MIMIC-IV 2014-2016 cohort (same models as primary paper)
    Test:  full eICU cohort
    Question: does the MIMIC-derived architecture ranking hold across datasets?

Features (basic 4, identical to MIMIC-IV primary analysis):
  age, gender_male, is_emergency, n_diagnoses

Outputs:
  outputs/eicu_within_results.csv    — Analysis 1 metrics × architecture × era
  outputs/eicu_transfer_results.csv  — Analysis 2 metrics × architecture
  outputs/eicu_paired_bootstrap.csv  — RF-GB slope differences (both analyses)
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

# ── config ────────────────────────────────────────────────────────────────────

MIMIC_DB = dict(host=os.environ.get("MIMIC_DB_HOST", "localhost"), port=5432, dbname="mimiciv",
                user=os.environ.get("MIMIC_DB_USER", "postgres"), password=os.environ["MIMIC_DB_PASSWORD"], connect_timeout=30)
EICU_DB  = dict(host=os.environ.get("MIMIC_DB_HOST", "localhost"), port=5432, dbname="eicu",
                user=os.environ.get("MIMIC_DB_USER", "postgres"), password=os.environ["MIMIC_DB_PASSWORD"], connect_timeout=30)

OUTPUTS      = Path(__file__).resolve().parents[1] / "outputs"
FEATURE_COLS = ["age", "gender_male", "is_emergency", "n_diagnoses"]
SEED         = 42
N_BOOT       = 1000


# ── models ────────────────────────────────────────────────────────────────────

MODELS = {
    "Random Forest":       RandomForestClassifier(
                               n_estimators=100, max_depth=5,
                               min_samples_leaf=100, random_state=SEED),
    "Logistic Regression": LogisticRegression(
                               C=1.0, max_iter=1000, random_state=SEED),
    "Gradient Boosting":   GradientBoostingClassifier(
                               n_estimators=100, max_depth=3,
                               learning_rate=0.1, random_state=SEED),
}


# ── cohort builders ───────────────────────────────────────────────────────────

def build_mimic_cohort() -> pd.DataFrame:
    """Rebuild MIMIC-IV 2014-2016 training cohort (4 features, basic model)."""
    q = """
    WITH icu_first AS (
        SELECT ie.subject_id, ie.hadm_id,
               ROW_NUMBER() OVER (
                   PARTITION BY ie.subject_id, ie.hadm_id ORDER BY ie.intime
               ) AS icu_seq
        FROM mimic_icu.icustays ie
    ),
    dx_count AS (
        SELECT hadm_id, COUNT(*) AS n_diagnoses
        FROM mimic_hosp.diagnoses_icd GROUP BY hadm_id
    )
    SELECT p.anchor_age AS age,
           (p.gender = 'M')::int AS gender_male,
           (a.admission_type ILIKE '%emergency%' OR
            a.admission_type ILIKE '%urgent%')::int AS is_emergency,
           COALESCE(dx.n_diagnoses, 0) AS n_diagnoses,
           a.hospital_expire_flag,
           p.anchor_year_group
    FROM icu_first ie
    JOIN mimic_core.admissions a ON ie.hadm_id = a.hadm_id
    JOIN mimic_core.patients   p ON ie.subject_id = p.subject_id
    LEFT JOIN dx_count         dx ON ie.hadm_id = dx.hadm_id
    WHERE ie.icu_seq = 1
      AND p.anchor_age >= 18
      AND p.anchor_year_group = '2014 - 2016'
    """
    conn = psycopg2.connect(**MIMIC_DB)
    df = pd.read_sql(q, conn); conn.close()
    return df


def build_eicu_cohort() -> pd.DataFrame:
    """
    Build eICU cohort: first ICU visit, adults, known outcome.

    Age '> 89' is recoded to 90. Emergency = admitted from Emergency Department.
    Diagnosis count comes from eicu_crd.diagnosis (ICD/string diagnoses per stay).
    """
    q = """
    WITH dx_count AS (
        SELECT patientunitstayid, COUNT(*) AS n_diagnoses
        FROM eicu_crd.diagnosis
        GROUP BY patientunitstayid
    )
    SELECT
        CASE WHEN p.age = '> 89' THEN 90
             WHEN p.age ~ '^[0-9]+$' THEN p.age::integer
             ELSE NULL END                                    AS age,
        (p.gender = 'Male')::int                              AS gender_male,
        (p.unitadmitsource = 'Emergency Department')::int     AS is_emergency,
        COALESCE(dx.n_diagnoses, 0)                           AS n_diagnoses,
        (p.hospitaldischargestatus = 'Expired')::int          AS hospital_expire_flag,
        p.hospitaldischargeyear                               AS year,
        p.hospitalid
    FROM eicu_crd.patient p
    LEFT JOIN dx_count dx ON p.patientunitstayid = dx.patientunitstayid
    WHERE p.unitvisitnumber = 1
      AND p.age != ''
      AND p.age IS NOT NULL
      AND p.hospitaldischargestatus IN ('Alive','Expired')
    """
    conn = psycopg2.connect(**EICU_DB)
    print("  Querying eICU cohort (diagnosis count join — ~30 s) …")
    df = pd.read_sql(q, conn); conn.close()
    df = df.dropna(subset=["age"])
    df = df[df["age"] >= 18].reset_index(drop=True)
    return df


# ── metrics ───────────────────────────────────────────────────────────────────

def cal_slope(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    eps = 1e-10
    logit = np.log(np.clip(y_pred, eps, 1-eps) / np.clip(1-y_pred, eps, 1))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def bootstrap_slope_ci(
    y_true: np.ndarray, y_pred: np.ndarray,
    n_boot: int = N_BOOT, seed: int = SEED,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(n_boot):
        idx = rng.choice(len(y_true), size=len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            s, _ = cal_slope(y_true[idx], y_pred[idx])
            slopes.append(s)
        except Exception:
            continue
    a = np.array(slopes)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def paired_bootstrap(
    y_true: np.ndarray, y_a: np.ndarray, y_b: np.ndarray,
    n_boot: int = N_BOOT, seed: int = SEED,
) -> tuple[float, float, float, float]:
    """Returns (mean_diff, ci_lo, ci_hi, p_a_gt_b) for slope(a) - slope(b)."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.choice(len(y_true), size=len(y_true), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            sa, _ = cal_slope(y_true[idx], y_a[idx])
            sb, _ = cal_slope(y_true[idx], y_b[idx])
            diffs.append(sa - sb)
        except Exception:
            continue
    d = np.array(diffs)
    return (float(d.mean()), float(np.percentile(d, 2.5)),
            float(np.percentile(d, 97.5)), float((d > 0).mean()))


def evaluate(
    name: str, label: str, y_true: np.ndarray, y_pred: np.ndarray,
) -> dict:
    slope, intercept = cal_slope(y_true, y_pred)
    ci_lo, ci_hi = bootstrap_slope_ci(y_true, y_pred)
    auroc = roc_auc_score(y_true, y_pred)
    sig = "†" if (ci_lo > 1.0 or ci_hi < 1.0) else " "
    print(f"    {name:<22} {label}: slope={slope:.3f} "
          f"[{ci_lo:.3f},{ci_hi:.3f}]{sig}  AUROC={auroc:.3f}")
    return dict(model=name, split=label, n=int(len(y_true)),
                n_events=int(y_true.sum()),
                cal_slope=slope, ci_lo=ci_lo, ci_hi=ci_hi,
                ci_excludes_1=int(ci_lo > 1.0 or ci_hi < 1.0),
                cal_intercept=intercept, auroc=auroc)


# ── Analysis 1: within-eICU temporal split ───────────────────────────────────

def analysis1_temporal(eicu: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Train on 2014, test on 2015."""
    print("\n── Analysis 1: Within-eICU temporal split (2014 → 2015) ──")
    train_df  = eicu[eicu["year"] == 2014].copy()
    test_df   = eicu[eicu["year"] == 2015].copy()

    X_all = train_df[FEATURE_COLS].values
    y_all = train_df["hospital_expire_flag"].values
    X_tr, X_int, y_tr, y_int = train_test_split(
        X_all, y_all, test_size=0.2, random_state=SEED, stratify=y_all)

    X_test = test_df[FEATURE_COLS].values
    y_test = test_df["hospital_expire_flag"].values

    print(f"  Train 2014: n={len(X_tr):,} | Internal test: n={len(X_int):,} "
          f"| Test 2015: n={len(X_test):,}")

    results, preds = [], {}
    for name, model in MODELS.items():
        model.fit(X_tr, y_tr)
        for label, Xv, yv in [("internal_2014", X_int, y_int),
                               ("temporal_2015", X_test, y_test)]:
            yp = model.predict_proba(Xv)[:, 1]
            results.append(evaluate(name, label, yv, yp))
        preds[name] = model.predict_proba(X_test)[:, 1]

    # Paired bootstrap on 2015
    print("\n  Paired bootstrap (2015 test set):")
    boot_rows = []
    for (a, b) in [("Random Forest", "Gradient Boosting"),
                   ("Random Forest", "Logistic Regression"),
                   ("Logistic Regression", "Gradient Boosting")]:
        md, cl, ch, p = paired_bootstrap(y_test, preds[a], preds[b])
        label = f"{a} - {b}"
        print(f"    {label}: {md:+.3f} [{cl:+.3f},{ch:+.3f}]  P={p:.3f}")
        boot_rows.append(dict(analysis="within_eicu_2015",
                              comparison=label,
                              mean_diff=md, ci_lo=cl, ci_hi=ch, p_a_gt_b=p))

    return results, boot_rows


# ── Analysis 2: cross-dataset transfer (MIMIC → eICU) ────────────────────────

def analysis2_transfer(eicu: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Train on MIMIC-IV 2014-2016, apply to full eICU cohort."""
    print("\n── Analysis 2: Cross-dataset transfer (MIMIC-IV → eICU) ──")

    print("  Loading MIMIC-IV training cohort …")
    mimic = build_mimic_cohort()
    X_all = mimic[FEATURE_COLS].values
    y_all = mimic["hospital_expire_flag"].values
    X_tr, X_int, y_tr, y_int = train_test_split(
        X_all, y_all, test_size=0.2, random_state=SEED, stratify=y_all)
    print(f"  MIMIC train: n={len(X_tr):,} | eICU test: n={len(eicu):,}")

    X_eicu = eicu[FEATURE_COLS].values
    y_eicu = eicu["hospital_expire_flag"].values

    results, preds = [], {}
    for name, model in MODELS.items():
        model.fit(X_tr, y_tr)
        # Internal MIMIC validation
        yp_int = model.predict_proba(X_int)[:, 1]
        results.append(evaluate(name, "mimic_internal", y_int, yp_int))
        # eICU transfer
        yp_eicu = model.predict_proba(X_eicu)[:, 1]
        results.append(evaluate(name, "eicu_transfer", y_eicu, yp_eicu))
        preds[name] = yp_eicu

    # Paired bootstrap on eICU
    print("\n  Paired bootstrap (eICU transfer):")
    boot_rows = []
    for (a, b) in [("Random Forest", "Gradient Boosting"),
                   ("Random Forest", "Logistic Regression"),
                   ("Logistic Regression", "Gradient Boosting")]:
        md, cl, ch, p = paired_bootstrap(y_eicu, preds[a], preds[b])
        label = f"{a} - {b}"
        print(f"    {label}: {md:+.3f} [{cl:+.3f},{ch:+.3f}]  P={p:.3f}")
        boot_rows.append(dict(analysis="mimic_to_eicu_transfer",
                              comparison=label,
                              mean_diff=md, ci_lo=cl, ci_hi=ch, p_a_gt_b=p))

    return results, boot_rows


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=== eICU Architecture Replication ===\n")

    print("Loading eICU cohort …")
    eicu = build_eicu_cohort()
    print(f"  {len(eicu):,} admissions  |  "
          f"mortality {eicu['hospital_expire_flag'].mean()*100:.1f}%  |  "
          f"2014: {(eicu['year']==2014).sum():,}  "
          f"2015: {(eicu['year']==2015).sum():,}")

    res1, boot1 = analysis1_temporal(eicu)
    res2, boot2 = analysis2_transfer(eicu)

    # Save
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(res1).to_csv(OUTPUTS / "eicu_within_results.csv", index=False)
    pd.DataFrame(res2).to_csv(OUTPUTS / "eicu_transfer_results.csv", index=False)
    pd.DataFrame(boot1 + boot2).to_csv(
        OUTPUTS / "eicu_paired_bootstrap.csv", index=False)

    print("\n=== Summary ===")
    print("\nWithin-eICU (2015 test):")
    for r in res1:
        if r["split"] == "temporal_2015":
            sig = "†" if r["ci_excludes_1"] else " "
            print(f"  {r['model']:<22} slope={r['cal_slope']:.3f} "
                  f"[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]{sig}")

    print("\nCross-dataset (MIMIC→eICU):")
    for r in res2:
        if r["split"] == "eicu_transfer":
            sig = "†" if r["ci_excludes_1"] else " "
            print(f"  {r['model']:<22} slope={r['cal_slope']:.3f} "
                  f"[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]{sig}")

    print("\nSaved to analysis/outputs/eicu_*.csv")


if __name__ == "__main__":
    main()
