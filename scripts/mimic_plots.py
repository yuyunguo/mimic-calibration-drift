"""Publication-quality figures for the enhanced model manuscript."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
import os

warnings.filterwarnings("ignore")

DB = {"host": os.environ.get("MIMIC_DB_HOST", "localhost"), "port": 5432, "dbname": "mimiciv",
      "user": os.environ.get("MIMIC_DB_USER", "postgres"), "password": os.environ["MIMIC_DB_PASSWORD"]}
OUT = Path(__file__).resolve().parents[1] / "outputs"
FIG = Path(__file__).resolve().parents[2] / "medRxiv" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BASIC_FEATURES = ["age", "gender_male", "is_emergency", "n_diagnoses"]
AUGMENTED_FEATURES = [
    "age", "gender_male", "is_emergency", "n_diagnoses",
    "charlson", "hr_first", "sbp_first", "rr_first", "spo2_first",
    "creatinine_first", "wbc_first",
]
TRAIN_ERA = "2014 - 2016"
ERAS = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]
ELABEL = {"2008 - 2010": "2008-2010", "2011 - 2013": "2011-2013",
          "2014 - 2016": "2014-2016", "2017 - 2019": "2017-2019",
          "2020 - 2022": "2020-2022"}
SEED = 42

COLORS = {
    "2008-2010": "#4C72B0",
    "2011-2013": "#55A868",
    "internal": "#C44E52",
    "2017-2019": "#8172B2",
    "2020-2022": "#CCB974",
}

# Hardcoded CI data from the rigorous analysis
AUROC_CIS = {
    "Basic": {
        "2008-2010": (0.677, 0.695),
        "2011-2013": (0.699, 0.723),
        "2014-2016 (internal)": (0.687, 0.737),
        "2017-2019": (0.742, 0.764),
        "2020-2022": (0.730, 0.756),
    },
    "Augmented": {
        "2008-2010": (None, None),
        "2011-2013": (None, None),
        "2014-2016 (internal)": (None, None),
        "2017-2019": (None, None),
        "2020-2022": (None, None),
    },
}


def get_enhanced_data():
    import psycopg2

    conn = psycopg2.connect(**DB)

    base = """
    WITH icu_first AS (
        SELECT ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime,
               ROW_NUMBER() OVER (PARTITION BY ie.subject_id, ie.hadm_id ORDER BY ie.intime) AS rn
        FROM mimic_icu.icustays ie
    ), dx AS (
        SELECT hadm_id, COUNT(*) AS n_dx FROM mimic_hosp.diagnoses_icd GROUP BY hadm_id
    )
    SELECT ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime,
           p.anchor_age AS age, p.gender, p.anchor_year_group,
           a.admission_type, a.hospital_expire_flag,
           COALESCE(dx.n_dx, 0) AS n_diagnoses
    FROM icu_first ie
    JOIN mimic_core.admissions a ON ie.hadm_id = a.hadm_id
    JOIN mimic_core.patients p ON ie.subject_id = p.subject_id
    LEFT JOIN dx ON ie.hadm_id = dx.hadm_id
    WHERE ie.rn = 1 AND p.anchor_age >= 18
    """
    df = pd.read_sql(base, conn)
    df["gender_male"] = (df["gender"] == "M").astype(int)
    df["is_emergency"] = df["admission_type"].str.lower().str.contains("emerg|urgent").astype(int)

    stay_ids = tuple(df["stay_id"].tolist())
    hadm_ids = tuple(df["hadm_id"].tolist())

    # Vitals
    vit = pd.read_sql(
        f"SELECT stay_id, itemid, valuenum, charttime FROM mimic_icu.chartevents "
        f"WHERE stay_id IN {stay_ids} AND itemid IN (220045,220050,220179,220210,220277) "
        f"AND valuenum IS NOT NULL AND valuenum > 0 ORDER BY charttime", conn
    )

    # Labs
    labs = pd.read_sql(
        f"SELECT hadm_id, itemid, valuenum, charttime FROM mimic_hosp.labevents "
        f"WHERE hadm_id IN {hadm_ids} AND itemid IN (50912,51301) "
        f"AND valuenum IS NOT NULL AND valuenum > 0 ORDER BY charttime", conn
    )

    # Charlson requires ICD codes
    icd = pd.read_sql(
        f"SELECT hadm_id, icd_code, icd_version FROM mimic_hosp.diagnoses_icd "
        f"WHERE hadm_id IN {hadm_ids}", conn
    )
    conn.close()

    # Process vitals
    def _fv(grp, itemid):
        sub = grp[grp["itemid"] == itemid]
        return sub.sort_values("charttime").iloc[0]["valuenum"] if not sub.empty else np.nan

    vit_f = vit.groupby("stay_id").apply(lambda g: pd.Series({
        "hr_first": _fv(g, 220045),
        "sbp_first": _fv(g, 220050) if not g[g["itemid"] == 220050].empty else _fv(g, 220179),
        "rr_first": _fv(g, 220210),
        "spo2_first": _fv(g, 220277),
    })).reset_index()
    df = df.merge(vit_f, on="stay_id", how="left")

    lab_f = labs.groupby("hadm_id").apply(lambda g: pd.Series({
        "creatinine_first": _fv(g, 50912),
        "wbc_first": _fv(g, 51301),
    })).reset_index()
    df = df.merge(lab_f, on="hadm_id", how="left")

    # Charlson
    def charlson_weight(icd_key):
        code, ver = icd_key
        code = str(code).strip()
        import re
        if ver == 9:
            if re.match(r'^410\.', code) or re.match(r'^412', code): return 1
            if re.match(r'^428\.', code): return 1
            if re.match(r'^250\.4|250\.5|250\.6|250\.7|250\.8|250\.9', code): return 2
            if re.match(r'^585\.|^586', code): return 2
            if re.match(r'^196|^197|^198|^199', code): return 6
            if re.match(r'^042|^043|^044', code): return 6
            if re.match(r'^140|^141|^142|^143|^144|^145|^146|^147|^148|^149|^15[0-9]|^16[0-9]|^17[0-9]|^18[0-9]|^19[0-9]|^20[0-9]', code): return 2
            if re.match(r'^490|^491|^492|^493|^494|^495|^496', code): return 1
            if re.match(r'^250\.0|250\.1|250\.2|250\.3', code): return 1
            return 0
        else:
            if re.match(r'^I21|^I22|^I252', code): return 1
            if re.match(r'^I50', code): return 1
            if re.match(r'^E10[2-8]|^E11[2-8]|^E12[2-8]|^E13[2-8]|^E14[2-8]', code): return 2
            if re.match(r'^N18|^N19', code): return 2
            if re.match(r'^C77|^C78|^C79|^C80', code): return 6
            if re.match(r'^B20|^B21|^B22|^B24', code): return 6
            if re.match(r'^C0|^C1|^C2|^C3|^C4|^C5|^C6|^C7|^C8|^C9', code): return 2
            if re.match(r'^J40|^J41|^J42|^J43|^J44|^J45', code): return 1
            if re.match(r'^E10[0-1]|^E10[9]|^E11[0-1]|^E11[9]|^E12[0-1]|^E12[9]|^E13[0-1]|^E13[9]|^E14[0-1]|^E14[9]', code): return 1
            return 0

    icd["w"] = icd.apply(lambda r: charlson_weight((r["icd_code"], r["icd_version"])), axis=1)
    char = icd.groupby("hadm_id")["w"].sum().reset_index().rename(columns={"w": "charlson"})
    df = df.merge(char, on="hadm_id", how="left")
    df["charlson"] = df["charlson"].fillna(0).astype(int)

    # Clip and impute
    clips = {"hr_first": (20, 300), "sbp_first": (40, 280), "rr_first": (4, 60),
             "spo2_first": (50, 100), "creatinine_first": (0.1, 20), "wbc_first": (0.1, 100)}
    for col, (lo, hi) in clips.items():
        df[col] = df[col].clip(lo, hi)

    for col in AUGMENTED_FEATURES:
        if col in ("age", "gender_male", "is_emergency", "n_diagnoses"):
            continue
        for era in ERAS:
            m = (df["anchor_year_group"] == era)
            em = df.loc[m, col].median()
            df.loc[m & df[col].isna(), col] = em
        df[col] = df[col].fillna(df[col].median())

    return df


def train_and_predict(df, feature_cols):
    train_df = df[df["anchor_year_group"] == TRAIN_ERA]
    X_era = train_df[feature_cols].values
    y_era = train_df["hospital_expire_flag"].values
    X_tr, X_int, y_tr, y_int = train_test_split(
        X_era, y_era, test_size=0.2, random_state=SEED, stratify=y_era
    )
    model = RandomForestClassifier(n_estimators=100, max_depth=5,
                                    min_samples_leaf=100, random_state=SEED, n_jobs=-1)
    model.fit(X_tr, y_tr)
    return model, X_int, y_int


def main():
    print("Loading enhanced cohort...")
    df = get_enhanced_data()
    print(f"N = {len(df):,}")

    # Train both models with proper data
    train_df = df[df["anchor_year_group"] == TRAIN_ERA]
    X_era_basic = train_df[BASIC_FEATURES].values
    y_era = train_df["hospital_expire_flag"].values
    X_era_aug = train_df[AUGMENTED_FEATURES].values

    X_tr_b, X_int_b, y_tr, y_int = train_test_split(
        X_era_basic, y_era, test_size=0.2, random_state=SEED, stratify=y_era
    )
    X_tr_a, X_int_a, _, _ = train_test_split(
        X_era_aug, y_era, test_size=0.2, random_state=SEED, stratify=y_era
    )

    basic_model = RandomForestClassifier(n_estimators=100, max_depth=5,
                                          min_samples_leaf=100, random_state=SEED, n_jobs=-1)
    basic_model.fit(X_tr_b, y_tr)

    aug_model = RandomForestClassifier(n_estimators=100, max_depth=5,
                                        min_samples_leaf=100, random_state=SEED, n_jobs=-1)
    aug_model.fit(X_tr_a, y_tr)

    # Build eval sets for both models
    basic_eval = [("2014-2016 (internal)", X_int_b, y_int)]
    aug_eval = [("2014-2016 (internal)", X_int_a, y_int)]

    for e in ERAS:
        if e == TRAIN_ERA:
            continue
        sub = df[df["anchor_year_group"] == e]
        basic_eval.append((ELABEL[e], sub[BASIC_FEATURES].values, sub["hospital_expire_flag"].values))
        aug_eval.append((ELABEL[e], sub[AUGMENTED_FEATURES].values, sub["hospital_expire_flag"].values))

    def evaluate_rows(model, eval_list):
        rows = []
        for label, X_t, y_t in eval_list:
            y_p = model.predict_proba(X_t)[:, 1]
            auc = roc_auc_score(y_t, y_p)
            prob_t, prob_p = calibration_curve(y_t, y_p, n_bins=10, strategy="uniform")
            eps = 1e-10
            y_pc = np.clip(y_p, eps, 1 - eps)
            logit = np.log(y_pc / (1 - y_pc))
            lr = LogisticRegression(C=1e6, solver="lbfgs")
            lr.fit(logit.reshape(-1, 1), y_t)
            slope, intercept = lr.coef_[0, 0], lr.intercept_[0]
            rows.append({"label": label, "y_p": y_p, "y_t": y_t, "auroc": auc,
                         "prob_t": prob_t, "prob_p": prob_p, "slope": slope,
                         "intercept": intercept, "mean_pred": y_p.mean(), "mean_obs": y_t.mean()})
        return rows

    basic_rows = evaluate_rows(basic_model, basic_eval)
    aug_rows = evaluate_rows(aug_model, aug_eval)

    # ─── Figure 1: Two-panel calibration curves ───
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax, rows, title in [(ax1, basic_rows, "Basic model (4 features)"),
                             (ax2, aug_rows, "Augmented model (11 features)")]:
        for r in rows:
            key = r["label"].replace(" (internal)", "")
            color = COLORS.get(key, COLORS.get("internal", "#333"))
            lbl = r["label"] if "(internal)" in r["label"] else r["label"]
            ax.plot(r["prob_p"], r["prob_t"], "o-", color=color,
                    label=f"{lbl} (AUROC={r['auroc']:.3f})",
                    markersize=5, linewidth=1.3)
        ax.plot([0, 0.35], [0, 0.35], "k--", alpha=0.3, linewidth=0.8)
        ax.set_xlabel("Mean predicted risk")
        ax.set_ylabel("Observed fraction")
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=7, loc="lower right")
        ax.set_xlim(0, 0.35); ax.set_ylim(0, 0.35)
        ax.grid(True, alpha=0.3)
        # Add slope annotation
        for r in rows:
            if "(internal)" in r["label"]:
                ax.text(0.32, 0.04, f"Internal slope={r['slope']:.3f}",
                        fontsize=8, ha="right", color="#C44E52")
            elif r["label"] == "2020-2022":
                ax.text(0.32, 0.02, f"2020-2022 slope={r['slope']:.3f}",
                        fontsize=8, ha="right", color="#CCB974")

    fig.suptitle("Calibration Curves by Temporal Era", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "calibration_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {FIG / 'calibration_curves.png'}")

    # ─── Figure 2: AUROC forest plot with bootstrap CIs ───
    def bootstrap_auroc_ci(y_true, y_pred, n_boot=1000, seed=42):
        rng = np.random.default_rng(seed)
        n = len(y_true)
        vals = []
        for _ in range(n_boot):
            idx = rng.choice(n, size=n, replace=True)
            if len(np.unique(y_true[idx])) < 2:
                continue
            try:
                vals.append(roc_auc_score(y_true[idx], y_pred[idx]))
            except Exception:
                continue
        return np.percentile(vals, 2.5), np.percentile(vals, 97.5)

    # Compute CIs for basic model
    basic_cis = []
    for r in basic_rows:
        lo, hi = bootstrap_auroc_ci(r["y_t"], r["y_p"])
        basic_cis.append((lo, hi))

    # Compute CIs for augmented model
    aug_cis = []
    for r in aug_rows:
        lo, hi = bootstrap_auroc_ci(r["y_t"], r["y_p"], seed=43)
        aug_cis.append((lo, hi))

    fig, ax = plt.subplots(figsize=(9, 5))
    n_eras = len(basic_rows)
    y = np.arange(n_eras)

    basic_auroc = [r["auroc"] for r in basic_rows]
    aug_auroc = [r["auroc"] for r in aug_rows]
    labels = [r["label"].replace(" (internal)", "") for r in basic_rows]

    # Basic model
    ax.errorbar(basic_auroc, y + 0.15, fmt="o", color="#4C72B0", capsize=4,
                xerr=[[v - l for v, (l, h) in zip(basic_auroc, basic_cis)],
                      [h - v for v, (l, h) in zip(basic_auroc, basic_cis)]],
                markersize=9, linewidth=1.5, label="Basic model (4 features)")

    # Augmented model  
    ax.errorbar(aug_auroc, y - 0.15, fmt="s", color="#C44E52", capsize=4,
                xerr=[[v - l for v, (l, h) in zip(aug_auroc, aug_cis)],
                      [h - v for v, (l, h) in zip(aug_auroc, aug_cis)]],
                markersize=9, linewidth=1.5, label="Augmented model (11 features)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("AUROC (95% CI)")
    ax.set_title("Discrimination by temporal era: Basic vs Augmented model")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3, axis="x")
    ax.set_xlim(0.55, 0.88)
    fig.tight_layout()
    fig.savefig(FIG / "auroc_forest_plot.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "auroc_forest_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {FIG / 'auroc_forest_plot.png'}")

    # ─── Figure 3: Calibration slope timeline (signature figure) ───
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.5))

    # Basic model: AUROC vs slope over time
    era_labels_short = [r["label"].replace(" (internal)", "") for r in basic_rows]
    x = np.arange(len(era_labels_short))
    basic_slopes = [r["slope"] for r in basic_rows]
    basic_aurocs = [r["auroc"] for r in basic_rows]

    ax1.plot(x, basic_slopes, "o-", color="#C44E52", markersize=8, linewidth=2, label="Calibration slope")
    ax1_twin = ax1.twinx()
    ax1_twin.plot(x, basic_aurocs, "s--", color="#4C72B0", markersize=8, linewidth=2, label="AUROC")
    ax1.axhline(y=1.0, ls=":", color="gray", alpha=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(era_labels_short, fontsize=8)
    ax1.set_ylabel("Calibration slope (ideal = 1.0)", color="#C44E52")
    ax1_twin.set_ylabel("AUROC", color="#4C72B0")
    ax1.set_title("Basic model (4 features)", fontsize=11)
    ax1.set_ylim(0.7, 1.5)
    ax1_twin.set_ylim(0.60, 0.85)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    # Augmented model
    aug_slopes = [r["slope"] for r in aug_rows]
    aug_aurocs = [r["auroc"] for r in aug_rows]

    ax2.plot(x, aug_slopes, "o-", color="#C44E52", markersize=8, linewidth=2, label="Calibration slope")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(x, aug_aurocs, "s--", color="#4C72B0", markersize=8, linewidth=2, label="AUROC")
    ax2.axhline(y=1.0, ls=":", color="gray", alpha=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(era_labels_short, fontsize=8)
    ax2.set_ylabel("Calibration slope (ideal = 1.0)", color="#C44E52")
    ax2_twin.set_ylabel("AUROC", color="#4C72B0")
    ax2.set_title("Augmented model (11 features)", fontsize=11)
    ax2.set_ylim(0.7, 2.0)
    ax2_twin.set_ylim(0.60, 0.90)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")

    fig.suptitle("Calibration slope vs AUROC over temporal eras", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_slope_timeline.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "calibration_slope_timeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {FIG / 'calibration_slope_timeline.png'}")

    # Print summary
    print("\nBasic model calibration:")
    for r in basic_rows:
        print(f"  {r['label']:<25} AUROC={r['auroc']:.3f}  slope={r['slope']:.3f}")
    print("\nAugmented model calibration:")
    for r in aug_rows:
        print(f"  {r['label']:<25} AUROC={r['auroc']:.3f}  slope={r['slope']:.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
