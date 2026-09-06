"""
Enhanced MIMIC-IV Temporal Validation: Basic vs Augmented Model Comparison.

Basic model: age, sex, admission type, diagnosis count
Augmented model: basic + Charlson index + first vitals + first labs

Compares calibration drift across 5 temporal eras for both models.
"""

from __future__ import annotations
import warnings
from pathlib import Path
import json
import re
import os

import numpy as np
import pandas as pd
import psycopg2
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

DB_CONFIG = {
    "host": os.environ.get("MIMIC_DB_HOST", "localhost"),
    "port": 5432,
    "dbname": "mimiciv",
    "user": os.environ.get("MIMIC_DB_USER", "postgres"),
    "password": os.environ["MIMIC_DB_PASSWORD"],
}

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 42
N_BOOTSTRAP = 1000
TRAIN_ERA = "2014 - 2016"

ERA_ORDER = [
    "2008 - 2010",
    "2011 - 2013",
    "2014 - 2016",
    "2017 - 2019",
    "2020 - 2022",
]
ERA_LABELS = {e: e.replace(" - ", "-") for e in ERA_ORDER}

BASIC_FEATURES = ["age", "gender_male", "is_emergency", "n_diagnoses"]
AUGMENTED_FEATURES = [
    "age", "gender_male", "is_emergency", "n_diagnoses",
    "charlson", "hr_first", "sbp_first", "rr_first", "spo2_first",
    "creatinine_first", "wbc_first",
]


def get_conn():
    return psycopg2.connect(**DB_CONFIG)


def build_enhanced_cohort() -> pd.DataFrame:
    """Build cohort with vitals, labs, and ICD codes for Charlson."""
    conn = get_conn()

    # --- Base cohort ---
    base_query = """
    WITH icu_first AS (
        SELECT ie.subject_id, ie.hadm_id, ie.stay_id,
               ie.intime,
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
        ie.subject_id, ie.hadm_id, ie.stay_id, ie.intime,
        p.anchor_age AS age, p.gender, p.anchor_year_group,
        a.admission_type, a.hospital_expire_flag,
        COALESCE(dx.n_diagnoses, 0) AS n_diagnoses
    FROM icu_first ie
    INNER JOIN mimic_core.admissions a ON ie.hadm_id = a.hadm_id
    INNER JOIN mimic_core.patients p ON ie.subject_id = p.subject_id
    LEFT JOIN dx_count dx ON ie.hadm_id = dx.hadm_id
    WHERE ie.icu_seq = 1 AND p.anchor_age >= 18
    """
    df = pd.read_sql(base_query, conn)
    df["gender_male"] = (df["gender"] == "M").astype(int)
    df["is_emergency"] = df["admission_type"].str.lower().str.contains(
        "emergency|urgent"
    ).astype(int)

    stay_ids = tuple(df["stay_id"].tolist())
    hadm_ids = tuple(df["hadm_id"].tolist())

    # --- First vital signs in ICU stay ---
    # Heart rate (220045), ABP systolic (220050), NBP systolic (220179),
    # Respiratory rate (220210), SpO2 (220277)
    vitals_query = f"""
    SELECT stay_id, itemid, valuenum, charttime
    FROM mimic_icu.chartevents
    WHERE stay_id IN {stay_ids}
      AND itemid IN (220045, 220050, 220179, 220210, 220277)
      AND valuenum IS NOT NULL
      AND valuenum > 0
    ORDER BY charttime
    """
    vitals = pd.read_sql(vitals_query, conn)

    # --- First lab values ---
    labs_query = f"""
    SELECT l.hadm_id, l.itemid, l.valuenum, l.charttime
    FROM mimic_hosp.labevents l
    WHERE l.hadm_id IN {hadm_ids}
      AND l.itemid IN (50912, 51301)
      AND l.valuenum IS NOT NULL
      AND l.valuenum > 0
    ORDER BY l.charttime
    """
    labs = pd.read_sql(labs_query, conn)

    # --- All ICD codes for Charlson ---
    icd_query = f"""
    SELECT d.hadm_id, d.icd_code, d.icd_version
    FROM mimic_hosp.diagnoses_icd d
    WHERE d.hadm_id IN {hadm_ids}
    """
    icd_codes = pd.read_sql(icd_query, conn)

    conn.close()

    # ---- Process vitals ----
    def first_vital(grp, itemid):
        sub = grp[grp["itemid"] == itemid]
        if sub.empty:
            return np.nan
        return sub.sort_values("charttime").iloc[0]["valuenum"]

    vitals_first = (
        vitals.groupby("stay_id")
        .apply(lambda g: pd.Series({
            "hr_first": first_vital(g, 220045),
            "sbp_first": first_vital(g, 220050) if not g[g["itemid"] == 220050].empty
                         else first_vital(g, 220179),
            "rr_first": first_vital(g, 220210),
            "spo2_first": first_vital(g, 220277),
        }))
        .reset_index()
    )

    df = df.merge(vitals_first, on="stay_id", how="left")

    # ---- Process labs ----
    def first_lab(grp, itemid):
        sub = grp[grp["itemid"] == itemid]
        if sub.empty:
            return np.nan
        return sub.sort_values("charttime").iloc[0]["valuenum"]

    labs_first = (
        labs.groupby("hadm_id")
        .apply(lambda g: pd.Series({
            "creatinine_first": first_lab(g, 50912),
            "wbc_first": first_lab(g, 51301),
        }))
        .reset_index()
    )

    df = df.merge(labs_first, on="hadm_id", how="left")

    # ---- Charlson Comorbidity Index from ICD codes ----
    def compute_charlson(grp) -> int:
        codes = set()
        for _, row in grp.iterrows():
            code = str(row["icd_code"]).strip()
            ver = row["icd_version"]
            prefix = f"ICD{ver}:"
            codes.add(prefix + code)

        score = 0
        for icd_key in codes:
            score += charlson_weight(icd_key)
        return score

    charlson_per_hadm = (
        icd_codes.groupby("hadm_id")
        .apply(compute_charlson)
        .reset_index()
        .rename(columns={0: "charlson"})
    )

    df = df.merge(charlson_per_hadm, on="hadm_id", how="left")
    df["charlson"] = df["charlson"].fillna(0).astype(int)

    return df


def charlson_weight(icd_key: str) -> int:
    """Return Charlson weight for an ICD code using Quan et al. mapping."""
    if icd_key.startswith("ICD9:"):
        code = icd_key.replace("ICD9:", "")
        return _match_icd9(code)
    elif icd_key.startswith("ICD10:"):
        code = icd_key.replace("ICD10:", "")
        return _match_icd10(code)
    return 0


def _match_icd9(code: str) -> int:
    """Quan et al. 2005 ICD-9-CM Charlson mapping. Returns weight."""
    # Myocardial Infarction (weight 1)
    if re.match(r'^410\.', code) or re.match(r'^412', code):
        return 1
    # Congestive Heart Failure (weight 1)
    if re.match(r'^398\.91|^402\.01|^402\.11|^402\.91|^404\.01|^404\.03|^404\.11|^404\.13|^404\.91|^404\.93|^425\.4|^425\.5|^425\.7|^425\.8|^425\.9|^428\.', code):
        return 1
    # Peripheral Vascular Disease (weight 1)
    if re.match(r'^093\.0|^437\.3|^440\.|^441\.|^443\.1|^443\.2|^443\.8|^443\.9|^447\.1|^557\.1|^557\.9|^V43\.4', code):
        return 1
    # Cerebrovascular Disease (weight 1)
    if re.match(r'^362\.34|^430|^431|^432|^433|^434|^435|^436|^437|^438', code):
        return 1
    # Dementia (weight 1)
    if re.match(r'^290\.|^294\.1|^331\.0|^331\.1[12]', code):
        return 1
    # Chronic Pulmonary Disease (weight 1)
    if re.match(r'^416\.8|^416\.9|^490|^491|^492|^493|^494|^495|^496|^497|^498|^499|^500|^501|^502|^503|^504|^505|^506\.4|^508\.1|^508\.8', code):
        return 1
    # Rheumatic Disease (weight 1)
    if re.match(r'^446\.5|^710\.0|^710\.1|^710\.2|^710\.4|^714\.0|^714\.1|^714\.2|^714\.8|^725', code):
        return 1
    # Peptic Ulcer Disease (weight 1)
    if re.match(r'^531|^532|^533|^534', code):
        return 1
    # Mild Liver Disease (weight 1)
    if re.match(r'^070\.2[23]|^070\.3[23]|^070\.4[23]|^070\.4[49]|^070\.5[49]|^456\.0|^456\.1|^456\.2[01]|^571\.0|^571\.2|^571\.3|^571\.4[0-9]|^571\.5|^571\.6|^571\.8|^571\.9|^572\.3|^572\.8|^573\.3|^573\.8|^573\.9|^V42\.7', code):
        return 1
    # Diabetes without complications (weight 1)
    if re.match(r'^250\.0|^250\.1|^250\.2|^250\.3', code):
        return 1
    # Diabetes with complications (weight 2)
    if re.match(r'^250\.4|^250\.5|^250\.6|^250\.7|^250\.8|^250\.9', code):
        return 2
    # Hemiplegia/Paraplegia (weight 2)
    if re.match(r'^334\.1|^342\.|^343\.|^344\.0|^344\.1|^344\.2|^344\.3|^344\.4|^344\.5|^344\.6|^344\.9', code):
        return 2
    # Renal Disease (weight 2)
    if re.match(r'^403\.01|^403\.11|^403\.91|^404\.02|^404\.03|^404\.12|^404\.13|^404\.92|^404\.93|^582\.|^583\.0|^583\.1|^583\.2|^583\.4|^583\.6|^583\.7|^585\.|^586|^588\.0|^V42\.0|^V45\.1|^V56\.', code):
        return 2
    # Cancer (any malignancy, weight 2)
    if re.match(r'^140|^141|^142|^143|^144|^145|^146|^147|^148|^149|^150|^151|^152|^153|^154|^155|^156|^157|^158|^159|^160|^161|^162|^163|^164|^165|^170|^171|^172|^174|^175|^176|^179|^180|^181|^182|^183|^184|^185|^186|^187|^188|^189|^190|^191|^192|^193|^194|^195|^200|^201|^202|^203|^204|^205|^206|^207|^208', code):
        return 2
    # Moderate/Severe Liver Disease (weight 3)
    if re.match(r'^456\.0|^456\.1|^456\.2[01]|^572\.2|^572\.3|^572\.4|^572\.8', code):
        return 3
    # Metastatic Solid Tumor (weight 6)
    if re.match(r'^196|^197|^198|^199\.0|^199\.1', code):
        return 6
    # AIDS/HIV (weight 6)
    if re.match(r'^042|^043|^044', code):
        return 6
    return 0


def _match_icd10(code: str) -> int:
    """Quan et al. 2011 ICD-10 Charlson mapping. Simplified core patterns."""
    # Myocardial Infarction (weight 1)
    if re.match(r'^I21|^I22|^I252', code):
        return 1
    # Congestive Heart Failure (weight 1)
    if re.match(r'^I099|^I110|^I130|^I132|^I255|^I420|^I425|^I426|^I427|^I428|^I429|^I43|^I50', code):
        return 1
    # Peripheral Vascular Disease (weight 1)
    if re.match(r'^I70|^I71|^I731|^I738|^I739|^I771|^I790|^I792|^K551|^K558|^K559|^Z958|^Z959', code):
        return 1
    # Cerebrovascular Disease (weight 1)
    if re.match(r'^G45|^G46|^H340|^I60|^I61|^I62|^I63|^I64|^I65|^I66|^I67|^I68|^I69', code):
        return 1
    # Dementia (weight 1)
    if re.match(r'^F00|^F01|^F02|^F03|^G30|^G311', code):
        return 1
    # Chronic Pulmonary Disease (weight 1)
    if re.match(r'^I278|^I279|^J40|^J41|^J42|^J43|^J44|^J45|^J46|^J47|^J60|^J61|^J62|^J63|^J64|^J65|^J66|^J67|^J684|^J701|^J703', code):
        return 1
    # Rheumatic Disease (weight 1)
    if re.match(r'^M05|^M06|^M315|^M32|^M33|^M34|^M351|^M353|^M360', code):
        return 1
    # Peptic Ulcer Disease (weight 1)
    if re.match(r'^K25|^K26|^K27|^K28', code):
        return 1
    # Mild Liver Disease (weight 1)
    if re.match(r'^B18|^I85|^I864|^K700|^K701|^K702|^K703|^K709|^K713|^K714|^K715|^K717|^K73|^K74|^K760|^K762|^K763|^K764|^K765|^K766|^K767|^K768|^K769|^Z944', code):
        return 1
    # Diabetes without complications (weight 1)
    if re.match(r'^E100|^E101|^E109|^E110|^E111|^E119|^E120|^E121|^E129|^E130|^E131|^E139|^E140|^E141|^E149', code):
        return 1
    # Diabetes with complications (weight 2)
    if re.match(r'^E102|^E103|^E104|^E105|^E106|^E107|^E108|^E112|^E113|^E114|^E115|^E116|^E117|^E118|^E122|^E123|^E124|^E125|^E126|^E127|^E128|^E132|^E133|^E134|^E135|^E136|^E137|^E138|^E142|^E143|^E144|^E145|^E146|^E147|^E148', code):
        return 2
    # Hemiplegia/Paraplegia (weight 2)
    if re.match(r'^G041|^G114|^G801|^G802|^G81|^G82|^G830|^G831|^G832|^G833|^G834|^G839', code):
        return 2
    # Renal Disease (weight 2)
    if re.match(r'^I120|^I131|^N01|^N03|^N07|^N11|^N18|^N19|^N250|^Z490|^Z491|^Z492|^Z940|^Z992', code):
        return 2
    # Cancer (any malignancy, weight 2)
    if re.match(r'^C0|^C1|^C2|^C3|^C4|^C5|^C6|^C7|^C8|^C9', code):
        return 2
    # Moderate/Severe Liver Disease (weight 3)
    if re.match(r'^I850|^I859|^I864|^K704|^K711|^K721|^K729|^K765|^K766|^K767', code):
        return 3
    # Metastatic Solid Tumor (weight 6)
    if re.match(r'^C77|^C78|^C79|^C80', code):
        return 6
    # AIDS/HIV (weight 6)
    if re.match(r'^B20|^B21|^B22|^B24', code):
        return 6
    return 0


def calc_ece(y_true, y_pred, n_bins=10):
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.clip(np.digitize(y_pred, bin_edges) - 1, 0, n_bins - 1)
    ece = 0.0
    for bi in range(n_bins):
        mask = bin_indices == bi
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(y_true)) * abs(y_true[mask].mean() - y_pred[mask].mean())
    return ece


def calibration_slope_intercept(y_true, y_pred):
    eps = 1e-10
    y_pred_clipped = np.clip(y_pred, eps, 1 - eps)
    logit_pred = np.log(y_pred_clipped / (1 - y_pred_clipped))
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(logit_pred.reshape(-1, 1), y_true)
    return lr.coef_[0, 0], lr.intercept_[0]


def evaluate_model(model, features, df, feature_cols):
    """Evaluate on all eras with bootstrap CIs."""
    TRAIN_ERA = "2014 - 2016"
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_era = train_df[feature_cols].values
    y_era = train_df["hospital_expire_flag"].values

    X_train, X_int, y_train, y_int = train_test_split(
        X_era, y_era, test_size=0.2, random_state=RNG_SEED, stratify=y_era
    )

    model.fit(X_train, y_train)

    results = []
    int_pred = model.predict_proba(X_int)[:, 1]
    int_slope, int_intercept = calibration_slope_intercept(y_int, int_pred)
    int_ece = calc_ece(y_int, int_pred)
    results.append({
        "era": "2014-2016", "role": "Internal test",
        "n": len(y_int), "n_events": int(y_int.sum()),
        "auroc": roc_auc_score(y_int, int_pred),
        "brier": brier_score_loss(y_int, int_pred),
        "ece": int_ece,
        "cal_slope": int_slope,
        "cal_intercept": int_intercept,
        "mean_pred": float(int_pred.mean()),
        "mean_obs": float(y_int.mean()),
    })

    for era in ERA_ORDER:
        if era == TRAIN_ERA:
            continue
        sub = df[df["anchor_year_group"] == era]
        if len(sub) < 100:
            continue
        X_test = sub[feature_cols].values
        y_test = sub["hospital_expire_flag"].values
        y_pred = model.predict_proba(X_test)[:, 1]

        slope, intercept = calibration_slope_intercept(y_test, y_pred)
        ece = calc_ece(y_test, y_pred)
        results.append({
            "era": ERA_LABELS[era], "role": "Temporal test",
            "n": len(y_test), "n_events": int(y_test.sum()),
            "auroc": roc_auc_score(y_test, y_pred),
            "brier": brier_score_loss(y_test, y_pred),
            "ece": ece,
            "cal_slope": slope,
            "cal_intercept": intercept,
            "mean_pred": float(y_pred.mean()),
            "mean_obs": float(y_test.mean()),
        })

    return results


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """Bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y_true))
    values = []
    for _ in range(n_boot):
        idx = rng.choice(indices, size=len(indices), replace=True)
        if len(np.unique(y_true[idx])) < 2:
            continue
        try:
            values.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    values = np.array(values)
    return {
        "value": metric_fn(y_true, y_pred),
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
    }


def risk_threshold_analysis(model, features, df, feature_cols, thresholds=[0.15, 0.20]):
    """Compute observed vs predicted mortality at risk thresholds for each era."""
    TRAIN_ERA = "2014 - 2016"
    train_df = df[df["anchor_year_group"] == TRAIN_ERA].copy()
    X_era = train_df[feature_cols].values
    y_era = train_df["hospital_expire_flag"].values
    X_train, _, y_train, _ = train_test_split(
        X_era, y_era, test_size=0.2, random_state=RNG_SEED, stratify=y_era
    )
    model.fit(X_train, y_train)

    rows = []
    for era in ERA_ORDER:
        sub = df[df["anchor_year_group"] == era]
        if len(sub) < 100:
            continue
        X_test = sub[feature_cols].values
        y_test = sub["hospital_expire_flag"].values
        y_pred = model.predict_proba(X_test)[:, 1]

        row = {"era": ERA_LABELS[era], "n": len(y_test)}
        for t in thresholds:
            high_risk = y_pred >= t
            n_high = high_risk.sum()
            if n_high > 0:
                obs_mort = y_test[high_risk].mean()
                pred_mort = y_pred[high_risk].mean()
            else:
                obs_mort = pred_mort = 0.0
            row[f"n_above_{t:.2f}"] = n_high
            row[f"prop_above_{t:.2f}"] = n_high / len(y_test) if len(y_test) > 0 else 0.0
            row[f"pred_mort_above_{t:.2f}"] = pred_mort
            row[f"obs_mort_above_{t:.2f}"] = obs_mort
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("=" * 72)
    print("Enhanced Model Analysis: Basic vs Augmented Calibration Drift")
    print("=" * 72, end="\n\n")

    # Step 1: Build enhanced cohort
    print("[1/5] Building enhanced cohort from MIMIC-IV...")
    df = build_enhanced_cohort()
    print(f"  Total admissions: {len(df):,}")
    print(f"  Mortality: {df['hospital_expire_flag'].mean():.3f}")
    print(f"  Features: {', '.join(BASIC_FEATURES)} (basic)")
    print(f"  Features: {', '.join(AUGMENTED_FEATURES)} (augmented)")

    # Print feature availability
    for col in AUGMENTED_FEATURES:
        n_missing = df[col].isna().sum() if col in df.columns else len(df)
        print(f"    {col}: {len(df) - n_missing}/{len(df)} available ({100 * (len(df) - n_missing) / len(df):.0f}%)")

    # Clip vitals to clinically plausible ranges before any analysis
    CLIP_RANGES = {
        "hr_first": (20, 300),
        "sbp_first": (40, 280),
        "rr_first": (4, 60),
        "spo2_first": (50, 100),
        "creatinine_first": (0.1, 20),
        "wbc_first": (0.1, 100),
    }
    for col, (lo, hi) in CLIP_RANGES.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)

    # Impute missing values with era-specific medians
    for col in AUGMENTED_FEATURES:
        if col in ("age", "gender_male", "is_emergency", "n_diagnoses"):
            continue
        for era in ERA_ORDER:
            mask = (df["anchor_year_group"] == era)
            era_median = df.loc[mask, col].median()
            df.loc[mask & df[col].isna(), col] = era_median
        # Global fallback
        df[col] = df[col].fillna(df[col].median())

    # Step 2: Describe cohort by era (after clipping)
    print("\n[2/5] Cohort characteristics by era:")
    print(f"{'Era':<20} {'n':<8} {'Age':<6} {'Charlson':<9} {'HR':<6} {'SBP':<6} {'RR':<6} {'SpO2':<6} {'Cr':<7} {'WBC':<7} {'Mort%':<6}")
    print("-" * 93)
    for era in ERA_ORDER:
        sub = df[df["anchor_year_group"] == era]
        if len(sub) < 100:
            continue
        print(
            f"{ERA_LABELS[era]:<20} {len(sub):<8} "
            f"{sub['age'].mean():<6.1f} "
            f"{sub['charlson'].mean():<9.1f} "
            f"{sub['hr_first'].mean():<6.0f} "
            f"{sub['sbp_first'].mean():<6.0f} "
            f"{sub['rr_first'].mean():<6.0f} "
            f"{sub['spo2_first'].mean():<6.1f} "
            f"{sub['creatinine_first'].mean():<7.2f} "
            f"{sub['wbc_first'].mean():<7.1f} "
            f"{sub['hospital_expire_flag'].mean() * 100:<6.2f}"
        )

    # Step 3: Train and evaluate Basic model
    print("\n[3/5] Training Basic model (4 features)...")
    basic_rf = RandomForestClassifier(
        n_estimators=100, max_depth=5, min_samples_leaf=100,
        random_state=RNG_SEED, n_jobs=-1,
    )
    basic_results = evaluate_model(basic_rf, BASIC_FEATURES, df, BASIC_FEATURES)

    print(f"{'Era':<20} {'AUROC':<10} {'Slope':<8} {'Intercept':<10} {'ECE':<8} {'Brier':<8}")
    print("-" * 64)
    for r in basic_results:
        print(
            f"{r['era']:<20} {r['auroc']:<10.3f} "
            f"{r['cal_slope']:<8.3f} {r['cal_intercept']:<+10.3f} "
            f"{r['ece']:<8.4f} {r['brier']:<8.4f}"
        )

    # Step 4: Train and evaluate Augmented model
    print("\n[4/5] Training Augmented model (11 features)...")
    aug_rf = RandomForestClassifier(
        n_estimators=100, max_depth=5, min_samples_leaf=100,
        random_state=RNG_SEED, n_jobs=-1,
    )
    aug_results = evaluate_model(aug_rf, AUGMENTED_FEATURES, df, AUGMENTED_FEATURES)

    print(f"{'Era':<20} {'AUROC':<10} {'Slope':<8} {'Intercept':<10} {'ECE':<8} {'Brier':<8}")
    print("-" * 64)
    for r in aug_results:
        print(
            f"{r['era']:<20} {r['auroc']:<10.3f} "
            f"{r['cal_slope']:<8.3f} {r['cal_intercept']:<+10.3f} "
            f"{r['ece']:<8.4f} {r['brier']:<8.4f}"
        )

    # Step 5: Side-by-side comparison
    print("\n[5/5] Calibration drift comparison: Basic vs Augmented")
    print(f"{'Era':<20} {'Basic Slope':<12} {'Aug Slope':<12} {'Basic ECE':<10} {'Aug ECE':<10} {'Basic AUROC':<12} {'Aug AUROC':<12}")
    print("-" * 78)
    for b, a in zip(basic_results, aug_results):
        print(
            f"{b['era']:<20} {b['cal_slope']:<12.3f} {a['cal_slope']:<12.3f} "
            f"{b['ece']:<10.4f} {a['ece']:<10.4f} "
            f"{b['auroc']:<12.3f} {a['auroc']:<12.3f}"
        )

    # Risk threshold analysis (augmented model)
    print("\n\nRisk Threshold Analysis (Augmented Model):")
    all_rt = risk_threshold_analysis(aug_rf, AUGMENTED_FEATURES, df, AUGMENTED_FEATURES, thresholds=[0.15, 0.20])
    for t in [0.15, 0.20]:
        tcol = f"{t:.2f}"
        print(f"\n  Threshold >= {t:.0%}:")
        print(f"  {'Era':<20} {'n_high':<8} {'%_high':<8} {'Pred Mort':<10} {'Obs Mort':<10} {'Δ':<10}")
        print("  " + "-" * 66)
        for _, row in all_rt.iterrows():
            delta = row[f"pred_mort_above_{tcol}"] - row[f"obs_mort_above_{tcol}"]
            print(
                f"  {row['era']:<20} {int(row[f'n_above_{tcol}']):<8} "
                f"{row[f'prop_above_{tcol}']:<8.3f} "
                f"{row[f'pred_mort_above_{tcol}']:<10.3f} "
                f"{row[f'obs_mort_above_{tcol}']:<10.3f} "
                f"{delta:<+10.3f}"
            )

    # Save results
    results_df = pd.DataFrame([
        {"model": "Basic", **r} for r in basic_results
    ] + [
        {"model": "Augmented", **r} for r in aug_results
    ])
    out_path = OUTPUT_DIR / "enhanced_model_comparison.csv"
    results_df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Summary for manuscript
    print("\n" + "=" * 72)
    print("MANUSCRIPT SUMMARY")
    print("=" * 72)

    # Calibration drift magnitude comparison
    basic_internal = basic_results[0]
    aug_internal = aug_results[0]
    basic_2022 = basic_results[-1]
    aug_2022 = aug_results[-1]

    print(f"\nInternal calibration (2014-2016):")
    print(f"  Basic:     slope={basic_internal['cal_slope']:.3f}, intercept={basic_internal['cal_intercept']:+.3f}, ECE={basic_internal['ece']:.4f}")
    print(f"  Augmented: slope={aug_internal['cal_slope']:.3f}, intercept={aug_internal['cal_intercept']:+.3f}, ECE={aug_internal['ece']:.4f}")

    print(f"\n2020-2022 calibration:")
    print(f"  Basic:     slope={basic_2022['cal_slope']:.3f}, intercept={basic_2022['cal_intercept']:+.3f}, ECE={basic_2022['ece']:.4f}")
    print(f"  Augmented: slope={aug_2022['cal_slope']:.3f}, intercept={aug_2022['cal_intercept']:+.3f}, ECE={aug_2022['ece']:.4f}")

    drift_basic = abs(basic_2022['cal_slope'] - 1.0) - abs(basic_internal['cal_slope'] - 1.0)
    drift_aug = abs(aug_2022['cal_slope'] - 1.0) - abs(aug_internal['cal_slope'] - 1.0)
    print(f"\nSlope drift magnitude (deviation from ideal, 2022 vs internal):")
    print(f"  Basic:     {drift_basic:+.3f}")
    print(f"  Augmented: {drift_aug:+.3f}")

    auroc_delta_basic = basic_2022['auroc'] - basic_internal['auroc']
    auroc_delta_aug = aug_2022['auroc'] - aug_internal['auroc']
    print(f"\nAUROC change 2022 vs internal:")
    print(f"  Basic:     {auroc_delta_basic:+.3f}")
    print(f"  Augmented: {auroc_delta_aug:+.3f}")

    # Risk threshold
    print(f"\nRisk threshold (augmented model, 2020-2022):")
    for t in [0.15, 0.20]:
        tcol = f"{t:.2f}"
        rt = all_rt[all_rt["era"] == "2020-2022"]
        if not rt.empty:
            pm = rt.iloc[0][f"pred_mort_above_{tcol}"]
            om = rt.iloc[0][f"obs_mort_above_{tcol}"]
            print(f"  Risk > {t:.0%}: predicted={pm:.3f}, observed={om:.3f}, Δ={pm-om:+.3f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
