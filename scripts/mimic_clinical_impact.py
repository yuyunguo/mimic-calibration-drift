"""MIMIC-IV: Clinical effect sizes and decision impact analysis."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
import os
warnings.filterwarnings("ignore")

DB = {"host": os.environ.get("MIMIC_DB_HOST", "localhost"), "port": 5432, "dbname": "mimiciv",
      "user": os.environ.get("MIMIC_DB_USER", "postgres"), "password": os.environ["MIMIC_DB_PASSWORD"]}
OUT = Path(__file__).resolve().parents[1] / "outputs"
FEATURES = ["age", "gender_male", "is_emergency", "n_diagnoses"]
TRAIN_ERA = "2014 - 2016"
ERAS = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
SEED = 42


def get_data():
    import psycopg2
    conn = psycopg2.connect(**DB)
    q = """
    WITH icu_first AS (
        SELECT subject_id, hadm_id, stay_id,
               ROW_NUMBER() OVER (PARTITION BY subject_id, hadm_id ORDER BY intime) AS rn
        FROM mimic_icu.icustays
    ), dx AS (
        SELECT hadm_id, COUNT(*) AS n_dx FROM mimic_hosp.diagnoses_icd GROUP BY hadm_id
    )
    SELECT ie.subject_id, p.anchor_age AS age, p.gender, p.anchor_year_group,
           a.admission_type, a.hospital_expire_flag, COALESCE(dx.n_dx, 0) AS n_diagnoses
    FROM icu_first ie
    JOIN mimic_core.admissions a ON ie.hadm_id = a.hadm_id
    JOIN mimic_core.patients p ON ie.subject_id = p.subject_id
    LEFT JOIN dx ON ie.hadm_id = dx.hadm_id
    WHERE ie.rn = 1 AND p.anchor_age >= 18
    """
    df = pd.read_sql(q, conn)
    conn.close()
    df["gender_male"] = (df["gender"] == "M").astype(int)
    df["is_emergency"] = df["admission_type"].str.lower().str.contains("emerg|urgent").astype(int)
    return df


def murphy_decomposition(y_true, y_pred):
    """Brier score decomposition into uncertainty, resolution, reliability."""
    n = len(y_true)
    base = y_true.mean()
    uncertainty = base * (1 - base)

    # Reliability: mean squared deviation from calibration curve
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(y_pred, bin_edges)
    bin_indices = np.clip(bin_indices, 1, n_bins) - 1

    reliability = 0.0
    resolution = 0.0
    for bi in range(n_bins):
        mask = bin_indices == bi
        nk = mask.sum()
        if nk == 0:
            continue
        ok = y_true[mask].mean()
        ek = y_pred[mask].mean()
        reliability += (nk / n) * (ok - ek) ** 2
        resolution += (nk / n) * (ok - base) ** 2

    brier = brier_score_loss(y_true, y_pred)
    # Brier = uncertainty - resolution + reliability
    return {
        "brier": brier,
        "uncertainty": uncertainty,
        "resolution": resolution,
        "reliability": reliability,
        "check": uncertainty - resolution + reliability,
    }


def decision_impact(y_true, y_pred, threshold, N_admissions=10000):
    """Compute clinical decision impact at a given threshold."""
    alerts = (y_pred >= threshold).sum()
    n = len(y_true)
    pos_rate = alerts / n

    tp = ((y_pred >= threshold) & (y_true == 1)).sum()
    fp = ((y_pred >= threshold) & (y_true == 0)).sum()

    sensitivity = tp / y_true.sum() if y_true.sum() > 0 else 0
    precision = tp / alerts if alerts > 0 else 0
    fpr = fp / (n - y_true.sum()) if (n - y_true.sum()) > 0 else 0

    projected_alerts = N_admissions * pos_rate
    projected_tp = N_admissions * tp / n

    return {
        "threshold": threshold,
        "pos_rate": pos_rate,
        "sensitivity": sensitivity,
        "precision": precision,
        "fpr": fpr,
        "alerts_per_10k": projected_alerts,
        "tp_per_10k": projected_tp,
    }


def main():
    df = get_data()
    print(f"N = {len(df):,}, mortality = {df['hospital_expire_flag'].mean():.3f}\n")

    # Train model
    train_df = df[df["anchor_year_group"] == TRAIN_ERA]
    X = train_df[FEATURES].values
    y = train_df["hospital_expire_flag"].values
    X_tr, X_int, y_tr, y_int = train_test_split(X, y, test_size=0.2,
                                                  random_state=SEED, stratify=y)
    model = RandomForestClassifier(n_estimators=100, max_depth=5,
                                    min_samples_leaf=100, random_state=SEED, n_jobs=-1)
    model.fit(X_tr, y_tr)

    # Evaluation sets
    evals = []
    evals.append(("2014-2016 (internal test)", "internal", X_int, y_int))
    for e in ERAS:
        if e == TRAIN_ERA:
            continue
        sub = df[df["anchor_year_group"] == e]
        label = e.replace(" - ", "-")
        evals.append((label, label, sub[FEATURES].values, sub["hospital_expire_flag"].values))

    # Collect results
    rows = []
    for label, _, X_t, y_t in evals:
        y_p = model.predict_proba(X_t)[:, 1]
        auc = roc_auc_score(y_t, y_p)
        brier = brier_score_loss(y_t, y_p)
        n = len(y_t)
        n_events = int(y_t.sum())

        # Murphy decomposition
        murph = murphy_decomposition(y_t, y_p)

        # Calibration slope
        eps = 1e-10
        y_pc = np.clip(y_p, eps, 1 - eps)
        logit = np.log(y_pc / (1 - y_pc))
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(logit.reshape(-1, 1), y_t)
        slope = lr.coef_[0, 0]
        intercept = lr.intercept_[0]

        # Decision impact at two thresholds
        impact_15 = decision_impact(y_t, y_p, 0.15)
        impact_20 = decision_impact(y_t, y_p, 0.20)

        rows.append({
            "label": label, "n": n, "n_events": n_events,
            "auroc": auc, "brier": brier,
            "brier_uncertainty": murph["uncertainty"],
            "brier_resolution": murph["resolution"],
            "brier_reliability": murph["reliability"],
            "mean_pred": y_p.mean(), "mean_obs": y_t.mean(),
            "slope": slope, "intercept": intercept,
            "t15_posrate": impact_15["pos_rate"],
            "t15_sens": impact_15["sensitivity"],
            "t15_prec": impact_15["precision"],
            "t15_alerts_10k": impact_15["alerts_per_10k"],
            "t20_alerts_10k": impact_20["alerts_per_10k"],
        })

    # Print report
    print(f"{'Set':<30} {'AUROC':<8} {'Brier':<8} {'Uncert':<8} {'Resolv':<8} {'Reliab':<8} {'Pred':<8} {'Obs':<8} {'Slope':<8}")
    print("-" * 100)
    for r in rows:
        print(f"{r['label']:<30} {r['auroc']:<8.3f} {r['brier']:<8.4f} "
              f"{r['brier_uncertainty']:<8.4f} {r['brier_resolution']:<8.4f} "
              f"{r['brier_reliability']:<8.4f} {r['mean_pred']:<8.4f} "
              f"{r['mean_obs']:<8.4f} {r['slope']:<8.3f}")

    print(f"\nDecision impact at threshold 0.15 (per 10,000 admissions):")
    print(f"{'Set':<30} {'PosRate':<8} {'Sens':<8} {'Prec':<8} {'Alerts':<8} {'TP/10k':<8}")
    print("-" * 65)
    for r in rows:
        print(f"{r['label']:<30} {r['t15_posrate']:<8.3f} {r['t15_sens']:<8.3f} "
              f"{r['t15_prec']:<8.3f} {r['t15_alerts_10k']:<8.0f} "
              f"{r['t15_posrate']*10000* r['mean_obs']/max(r['mean_pred'],0.001):<8.1f}")

    # Save
    pd.DataFrame(rows).to_csv(OUT / "mimic_clinical_impact.csv", index=False)
    print(f"\nSaved: {OUT / 'mimic_clinical_impact.csv'}")

    # Summary
    print("\n" + "=" * 60)
    print("CLINICAL INTERPRETATION")
    print("=" * 60)
    internal = rows[0]
    max_drift = max(abs(r["mean_pred"] - r["mean_obs"]) for r in rows)
    worst_era = max(rows, key=lambda r: abs(r["mean_pred"] - r["mean_obs"]))
    print(f"\nCalibration drift: max {max_drift:.3f} ({worst_era['label']}: "
          f"pred={worst_era['mean_pred']:.3f}, obs={worst_era['mean_obs']:.3f})")
    print(f"Internal calibration error: {abs(internal['mean_pred'] - internal['mean_obs']):.3f}")
    print(f"Unexpected drift (beyond internal): "
          f"{max_drift - abs(internal['mean_pred'] - internal['mean_obs']):.3f}")

    print(f"\nBrier decomposition reveals:")
    print(f"  Internal: reliability={internal['brier_reliability']:.4f}, resolution={internal['brier_resolution']:.4f}")
    for r in rows[1:]:
        rel_diff = r['brier_reliability'] - internal['brier_reliability']
        res_diff = r['brier_resolution'] - internal['brier_resolution']
        print(f"  {r['label']:<20}: reliability diff={rel_diff:+.4f}, resolution diff={res_diff:+.4f}")

    print(f"\nDecision impact at threshold 0.15:")
    print(f"  Internal: {internal['t15_alerts_10k']:.0f} alerts/10k admissions")
    for r in rows[1:]:
        alert_diff = r['t15_alerts_10k'] - internal['t15_alerts_10k']
        sens_diff = r['t15_sens'] - internal['t15_sens']
        print(f"  {r['label']:<20}: {r['t15_alerts_10k']:.0f} alerts/10k "
              f"(Δ = {alert_diff:+.0f}), sens Δ = {sens_diff:+.3f}")


if __name__ == "__main__":
    main()
