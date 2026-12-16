# Pre-registered Revised Analysis Plan (v2)

**Manuscript:** Model Architecture Substantially Moderates Calibration Robustness Under Temporal
Shift in ICU Mortality Prediction (MDPI *Bioengineering*; returned by the academic editor before
peer review).

**Registered:** 2026-10-20. No revised model has been fit and no revised result has been seen.

**Status:** frozen at commit. Any later change is logged in Section 13 with date and reason.

---

## 1. Rationale

The editor raised four methodological concerns. Our own audit added further defects. All of them
are listed below so that the revised analysis is judged against them, not against the original.

| # | Defect | Location | Consequence |
|---|---|---|---|
| D1 | Diagnosis count and Charlson use **all** `diagnoses_icd` codes for the admission. These are billing codes assigned at discharge. | `option_a_architecture_analysis.py` (`dx_count` CTE); `enhanced_model.py` | Post-outcome information leaks into every model. |
| D2 | Imputation uses the median of the whole era, including held-out rows and test eras. | `enhanced_model.py:493-502` | Transductive preprocessing leakage (augmented model). |
| D3 | The 80/20 split is not grouped by patient. | `option_a_architecture_analysis.py:347`; `eicu_architecture_replication.py:221` | The same patient can appear in train and internal test. |
| D4 | A single split, no validation set, and fixed hyperparameters. | All architecture scripts | Split variability is unknown, and baselines are not tuned. |
| D5 | The "calibration intercept" is fitted jointly with the slope. | `calibration_slope_intercept` (`option_a_architecture_analysis.py:110`) | It is not calibration-in-the-large, yet the manuscript interprets it as if it were. |
| D6 | `age = anchor_age` gives age at the anchor year, not age at admission. | Cohort SQL | Age is misspecified for admissions outside the anchor year. |
| D7 | The prospective RF−GB slope gap (+0.19) is almost entirely present at the internal test (+0.18). | Manuscript, Table 2 | The "robustness" claim conflates development-time miscalibration with drift. |
| D8 | The novelty statement ("prior work does not examine which architectures drift") is contradicted by Davis et al. 2017, which compared regression and ML models. | `manuscript.tex:184, 1375` | The positioning is not defensible. |
| D9 | The Charlson mapping cannot match most ICD-9 codes. MIMIC-IV stores ICD-9 codes without a decimal point and space-padded (`4280   `), but the patterns require one (`^428\.`). Verified against the database: `4280` (heart failure), `41071` (MI), `25040` (diabetes with complications), `5849`, and `V5631` all score 0. The code also **sums weights over every code** instead of counting each category once, and ignores the hierarchies (metastatic over cancer, severe over mild liver). | `enhanced_model.py` (`charlson_weight`, `_match_icd9`) | The index was ICD-10-correct and ICD-9-broken, so it changed with the coding system (ICD-9 until October 2015, inside the training era). This is era-correlated measurement error and plausibly explains the augmented model's internal slope of 1.476. |
| D10 | **Eras are anchor-year groups, not admission calendar years.** The group is the real-time window of the patient's anchor year; admissions can occur years before or after it (offset range −14 to +15 years). In the cohort, the share of admissions occurring in the anchor year is 36.7% (2008–10), 58.3% (2011–13), 68.2% (2014–16), 79.4% (2017–19), and 92.0% (2020–22); 44.5% of "2008–2010" admissions occur 3 or more years after the anchor year (maximum 15). ICD-10 codes, which only exist from October 2015, appear in 29% of all admissions in the 2008–2010 group. | `patients.anchor_year_group` | The "retrospective" eras are not retrospective in calendar time, and the training era mixes calendar years. The reversal analysis and every temporal claim rest on this. |
| D11 | The cohort is not patient-independent. There are 85,242 admissions from 65,366 patients (23% repeat admissions). The manuscript says the first-ICU-stay rule removes non-independent repeat observations, but it only removes repeat ICU stays within one hospitalization. | `manuscript.tex:248-252` | Dependence inflates precision, and the split/bootstrap were not grouped (D3). |
| D12 | Raw diagnosis counts encode the coding system. Within the same era group, the mean number of ICD codes per admission is 9.8 (ICD-9) versus 12.8–15.1 (ICD-10). | `mimic_hosp.diagnoses_icd` | Any code-count feature shifts with the October 2015 transition, independent of patient acuity. |
| D13 | The emergency flag does not match the manuscript text. Code: `lower(admission_type) ~ 'emergency|urgent'`. MIMIC-IV values are abbreviated: `EW EMER.` (51.3% of first-ICU admissions) and `DIRECT EMER.` (3.4%) were coded 0; only `URGENT` (15.8%) was coded 1. | `option_a_architecture_analysis.py`, `enhanced_model.py` | The feature labelled "emergency or urgent admission" is actually "urgent admission only". |

**Data version:** the manuscript cited MIMIC-IV v2.2. The database is **v3.1** (confirmed by the
author: 364,627 patients, 546,028 admissions, 2020–2022 anchor group). This was corrected in the
sources on 2026-10-20. The admission count is inconsistent across files (85,242 vs 85,244) and will
be recomputed from the revised cohort.

## 2. Original estimates (reference values; v1 pipeline)

Calibration slope by architecture and era:

| Era | RF | LR | GB |
|---|---|---|---|
| 2014–16 internal test | 1.014 | 0.938 | 0.834 |
| 2017–19 | 1.221 | 1.097 | 1.030 |
| 2020–22 | 1.209 | 1.080 | 1.021 |

Derived contrasts:

| Contrast | 2017–19 | 2020–22 |
|---|---|---|
| **Absolute** RF − GB | +0.191 [+0.166, +0.218] | +0.187 [+0.154, +0.224] |
| **Absolute** RF − LR | +0.123 [+0.098, +0.148] | +0.131 [+0.103, +0.161] |
| **Drift** (era − internal) RF − GB | +0.011 | +0.008 |
| **Drift** (era − internal) RF − LR | +0.048 | +0.053 |

The drift contrasts were derived from the published point estimates. No CI was computed in v1.

## 3. Estimands

- **A (deployment calibration):** the difference in calibration slope between architectures within
  a prospective era. This is what a deployed model delivers.
- **D (calibration drift, the robustness estimand):** the difference between architectures in the
  *change* of slope from the internal test to a prospective era, i.e.
  `(s_era − s_int)_RF − (s_era − s_int)_GB`. This is what "robustness under temporal shift" means.
- The claim that architecture moderates robustness requires **D**. A significant A alone means
  architecture determines development-time calibration, not drift.

## 4. Cohort

- **Data:** MIMIC-IV v3.1.
- **Inclusion:**
  - first ICU stay per hospital admission (`icu_seq = 1`);
  - age at admission ≥ 18 years, where age = `anchor_age + (year(admittime) − anchor_year)`.
- **Two era definitions (D10).** Era labels are the five anchor-year groups in both.
  - **CAL (primary): calendar-exact eras.** Keep only admissions with
    `year(admittime) = anchor_year`. These are the only admissions whose true calendar year is
    guaranteed to lie inside their group's window, so the temporal ordering of eras is exact.
    The development era and all test eras are drawn from this subset. Expected sizes:
    about 10,000 / 10,300 / 11,150 / 11,500 / 8,800 admissions.
  - **AYG (v1 definition, sensitivity S5): all admissions** assigned to the era of their
    patient's anchor-year group. Retained for continuity with v1 and to quantify how much era
    misclassification altered the original results. Its "retrospective" eras are not
    retrospective in calendar time and are labelled accordingly.
  - **EST (sensitivity S12):** all admissions assigned by estimated calendar year
    `g_start + 1 + (year(admittime) − anchor_year)`, where `g_start` is the first year of the
    anchor group (uncertainty ±1 year).
  - Population caveat for CAL: selecting `offset = 0` favors patients early in their record at
    this hospital, so prior-history features are sparser. This is reported (Section 5) and
    AYG/EST show whether conclusions depend on it.
- **Patient independence (D11):**
  - eras are assigned per patient, so no patient can span eras by construction; this is verified
    empirically and reported;
  - a patient can have several admissions within an era. Every split and every bootstrap is
    grouped by `subject_id`; the number of admissions per patient is reported, and S3 keeps one
    admission per patient.
- **Outcomes:**
  - **Primary:** in-hospital mortality (`hospital_expire_flag`).
  - **Secondary (S10):** 30-day mortality from `admittime`, using `deathtime` or `patients.dod`
    (state death records capture out-of-hospital deaths). This guards against drift in
    hospice-discharge practice, which can lower in-hospital mortality with no change in risk.

## 5. Predictor sets (two co-primary sets)

**F1: admission time (prediction at ICU admission).**

| Feature | Definition |
|---|---|
| `age` | Age at admission (Section 4) |
| `gender_male` | 1 = male |
| `is_emergency` | 1 for `EW EMER.`, `DIRECT EMER.`, or `URGENT`; 0 otherwise (D13) |
| `n_prior_adm` | Number of prior hospitalizations of the same `subject_id` with `prior.dischtime < index.admittime` and `index.admittime − prior.admittime ≤ 365 d` (utilization; independent of the coding system) |
| `charlson_prior` | Charlson Comorbidity Index from the ICD codes of those prior admissions (definition below); 0 if none |

**Charlson (D9, D12):** Quan et al. 2005 coding algorithms for ICD-9-CM and ICD-10 (17 categories).
- ICD-9 codes are matched after stripping whitespace and with no decimal point.
- Each category counts once per patient. Hierarchies apply (metastatic over any cancer, severe
  over mild liver disease, complicated over uncomplicated diabetes).
- Original Charlson weights (1, 2, 3, 6).
- The implementation is checked in unit tests against hand-written cases and was cross-validated
  against an independent reference implementation (`comorbidipy`, Quan variant) on every distinct
  code in MIMIC-IV v3.1: 0 discordant (code, category) pairs among 28,583 distinct codes.
- The raw code count (`n_prior_dx`) is **not** a primary predictor because it encodes the coding
  system (D12). It enters only sensitivity S6b.

**F2: 24-hour landmark (prediction at 24 h after ICU admission).** F2 contains F1 plus:
- the first ICU heart rate, systolic BP, respiratory rate, SpO₂ (all charted within 24 h of ICU
  admission), and the first creatinine and WBC between hospital admission and 24 h after ICU
  admission;
- first-day SOFA: `max(sofa_24hours)` over hours 0–24 from `mimic_derived.sofa`.

Expected effect: removing the discharge-coded diagnosis count will lower F1 discrimination
relative to v1 (AUROC of about 0.71). F2 is the clinically realistic model.

F2 excludes patients who died or left the ICU within 24 h. F2 is the clinically realistic model;
the editor-facing comparisons are reported for both F1 and F2.

**Preprocessing:**
- Clipping (existing plausible ranges), median imputation, and missingness indicators all sit inside
  an sklearn `Pipeline` fit on the training data of each fit only.
- `n_prior_adm` and `charlson_prior` get a `log1p` transform (trees are invariant to it; it conditions
  the LR fit).
- LR additionally gets a `StandardScaler`.

**Look-back:** fixed at 365 days, because MIMIC-IV coverage starts in 2008 and an unbounded window
would give later eras longer histories. The per-era proportion with `n_prior_adm = 0` is reported.

## 6. Validation design (MIMIC-IV development era, 2014–2016)

### 6.1 Layer 1: primary model
- **Split:** `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`, grouped by
  `subject_id`. Folds 14/3/3 give train (70%), validation (15%), and internal test (15%). The
  internal test set is untouched until final evaluation.
- **Tuning:** fit on train and score each grid configuration by validation **log-loss**. Calibration
  slope is never a selection criterion. Refit the selected configuration on train.
- **GB rounds:** 1–1000, chosen as the argmin of validation log-loss over `staged_predict_proba`.
- **Seeds:** RF and GB are refit with seeds {42, …, 46}, and the spread across seeds is reported.

### 6.2 Layer 2: split robustness (primary inference)
- **Outer loop:** repeated `StratifiedGroupKFold` on train+val, 5 folds × 5 repeats = 25 outer fits.
- **Inner loop:** 3-fold grouped CV for grid selection and GB round selection.
- Each outer model is applied unchanged to the Layer-1 internal test set and to every temporal era.
  Because the internal slope `s_int` is computed on the same locked internal test set for every
  outer model, estimand D is well defined per fit.

### 6.3 Hyperparameter grids (fixed)

| Model | Grid |
|---|---|
| RF | `n_estimators = 500`; `max_depth ∈ {5, 10, None}`; `min_samples_leaf ∈ {20, 100}`; `max_features ∈ {sqrt, 1.0}` (12 configurations) |
| GB (sklearn) | `learning_rate ∈ {0.05, 0.1}`; `max_depth ∈ {2, 3, 5}`; `subsample ∈ {0.8, 1.0}`; rounds by early stopping (12 configurations) |
| LR | `C ∈ {0.01, 0.1, 1, 10, 100}`; `lbfgs`; `max_iter = 5000` (5 configurations) |
| XGBoost (extension) | Mirrors the GB grid |

## 7. Endpoints and inference

### 7.1 Calibration metrics (Van Calster hierarchy)
- **Calibration-in-the-large (CITL):** intercept of a logistic model of the outcome with the
  predicted logit as an **offset**, i.e. with the slope fixed at 1. This replaces the v1 joint
  intercept (D5).
- **Weak calibration:** calibration slope from logistic recalibration on the predicted logit.
- **Moderate calibration:**
  - a flexible calibration curve (loess, span 0.75) with bootstrap bands;
  - ICI, E50, and E90 (Austin & Steyerberg);
  - ECE with 10 uniform and 10 quantile bins.
- **Other metrics:**
  - Brier score and log-loss;
  - AUROC;
  - accuracy at 0.5 (reported because the editor asked for it; uninformative at about 11%
    prevalence);
  - net benefit at thresholds 0.05–0.50 (decision-curve analysis) per era.

### 7.2 Primary contrasts

Each contrast is evaluated for both prospective eras (2017–19 and 2020–22), giving 8 per
predictor set:

| Estimand | RF vs GB | RF vs LR |
|---|---|---|
| A (absolute slope) | RF − GB | RF − LR |
| D (drift) | RF − GB | RF − LR |

- **Within each predictor set:** Holm correction at α = 0.05, two-sided, across the 8 contrasts.
- **Across predictor sets:** a claim is supported only if it holds in **both** F1 and F2. This is an
  intersection–union test, so no further correction is needed.

### 7.3 Two-level uncertainty (Layer 2)
- Each of the 25 outer models gets B = 200 grouped bootstrap resamples. Each resample draws the
  internal test set and the era jointly.
- The resample indices are shared across architectures, so the comparisons are paired.
- The 5,000 pooled draws give percentile 95% CIs and p = 2·min(P(Δ ≤ 0), P(Δ ≥ 0)), floored at
  1/5000.
- Layer 1 reports single-model estimates with 1,000 grouped bootstrap resamples for continuity with
  v1.

### 7.4 Sample-size adequacy
- Following Riley et al.'s framework for external validation, compute the precision of the
  calibration slope achieved in each era.
- Adequacy is defined as a 95% CI width ≤ 0.20.
- Eras that fail this are flagged, and their contrasts are interpreted descriptively.

## 8. Analyses targeting the robustness claim

### 8.1 Architecture vs. configuration (variance decomposition)
- Fit every grid configuration of RF, GB, and LR in Layer 1, 29 configurations in total. Record the
  internal slope, era slopes, and drift for each.
- Decompose the variance of drift (and of the absolute slope) into between-architecture and
  within-architecture parts (one-way ANOVA, η²).
- Pre-specified reading: architecture explains drift only if the between-architecture share is
  ≥ 50% **and** the ranges of drift across configurations do not overlap between architectures.

### 8.2 Development-time recalibration arm
Standard practice is to calibrate models at development, so we test whether architecture still
matters after that step.
- **Layer 1:** Platt and isotonic calibrators are fit on the **validation set** and applied unchanged
  to the internal test set and all eras.
- **Layer 2:** `CalibratedClassifierCV(method ∈ {sigmoid, isotonic}, cv = 3 grouped inner folds,
  ensemble = False)`.
- Estimands A and D are re-estimated for the calibrated models.
- **Pre-specified reading:**
  - if A disappears after development-time calibration while D does not change, the
    recommendation becomes "calibrate at development; architecture is secondary";
  - if A persists, architecture matters beyond calibration.

### 8.3 Mechanism measurements (descriptive; the predictions are stated in advance)
- **All architectures:** SD of the predicted logit per era.
- **RF:** per-patient variance of tree-level probabilities, and tree-vote agreement (the share of
  trees on the majority side of the base rate).
- **GB:** cumulative absolute stage contribution Σ|η·h_m(x)| and the share of the logit contributed
  by the first 10% of stages.
- **Stated prediction of the aggregation account:** at the internal test, RF has a lower logit SD
  than GB, and RF's inter-tree variance is inversely related to its era-level slope. If these fail,
  the mechanism section is removed or reframed.

### 8.4 Decomposition of the shift
For each prospective era, the observed slope change is split into three parts:
- **Label (prior) shift:** adjust the model's logits by the era-to-training log prevalence ratio
  (Saerens-type prior correction) and recompute the slope. The remaining change is not explained by
  prevalence.
- **Covariate shift:**
  - fit a domain classifier (training era vs. target era; grouped 5-fold; gradient boosting) and
    form importance weights, clipped at the 1st and 99th percentiles;
  - compute the weighted calibration slope on the internal test set, reweighted to the target
    era's covariate distribution. This is the slope expected from covariate shift alone;
  - report the effective sample size of the weighted set.
- **Residual:** observed − (label + covariate) is attributed to concept shift.
- Done for each architecture with Layer-1 models, with 1,000 grouped bootstrap resamples.

## 9. Sensitivity analyses (pre-specified; none replaces the primary analysis)

| ID | Change |
|---|---|
| S2 | Original leaky `n_diagnoses` (all codes for the admission) added to F1, under the new validation pipeline. Isolates the effect of the leakage from the effect of the validation design. |
| S3 | One admission per patient (first eligible). |
| S4 | Original a-priori hyperparameters under the new pipeline. |
| S5 | **AYG eras (v1 definition):** all admissions assigned by anchor-year group (Section 4). Quantifies how era misclassification changed the original results. |
| S6a | Unbounded prior-history look-back. |
| S6b | Raw prior diagnosis count `n_prior_dx` added to F1 (coding-system confounded; see D12), with and without an ICD-version indicator. |
| S7 | Admission-time augmented model: F1 plus first vitals and labs but no SOFA and no landmark. |
| S8 | Contemporaneous Platt recalibration (fit on 2017–19, evaluate on 2020–22) on the Layer-2 fold models. |
| S9 | XGBoost, and depth-matched RF and GB (RF depth 3, GB depth 5). |
| S10 | 30-day mortality outcome (Section 4). |
| S11 | 2020–22 excluding admissions with ICD-10 U07.1. Because the code is assigned at discharge, this sensitivity conditions on post-admission information; it is interpreted with that caveat. |
| S12 | **EST eras:** all admissions assigned by estimated calendar year (Section 4). |

## 10. eICU external validation (not part of the MIMIC Holm families; replication)

- **Cohort:**
  - 2014 is the development year and 2015 the temporal test.
  - Grouping is by `uniquepid`. Patients appearing in both years are reported and excluded from the
    2015 test.
- **Predictor sets:**
  - **F1-eICU:** age (`> 89` → 90), sex, emergency admission, and diagnoses with
    `diagnosisoffset ≤ 60`. Prediction is at admission.
  - **F2-eICU:** F1-eICU features plus diagnoses with `diagnosisoffset ≤ 1440`, under a 24-h
    landmark that excludes `unitdischargeoffset < 1440`.
- **Validation:** Layers 1–2 as in Section 6, with the same estimands A and D.
- **Clinical benchmark:**
  - APACHE IVa `predictedhospitalmortality` (`apacheversion = 'IVa'`; values of −1 are excluded).
  - It is evaluated on the F2-eICU landmark cohort in the 2014 internal test and in 2015, with the
    same metrics as the ML models.
  - This places the ML drift against an established, externally developed score.
- **Hospital heterogeneity:**
  - per-hospital calibration slopes in 2015, for hospitals with ≥ 100 admissions and ≥ 20 deaths;
  - random-effects meta-analysis (REML, Hartung–Knapp) of the slopes and of the per-hospital
    RF − GB difference;
  - I², τ², a 95% prediction interval, and a forest plot.
- **Geographic validation:**
  - leave-one-region-out over `hospital.region` (Midwest, Northeast, South, West; hospitals with a
    missing region are excluded);
  - train on the 2014 data of three regions and test on the held-out region in 2015, which
    combines a temporal and a geographic shift.
- **Hospital-clustered bootstrap** (`hospitalid`) as a sensitivity analysis.
- **Held-out test of the v1 recalibration trigger:**
  - the rule "slope > 1.10 and 95% CI excludes 1" is fixed as published;
  - it is evaluated in eICU and in revised MIMIC, by asking whether a triggered Platt
    recalibration improves calibration and whether untriggered models needed it;
  - this rule was derived from v1 MIMIC data, so this is its first out-of-sample test.

## 11. Training diagnostics and generalization gap (the editor's concerns 3 and 4)

**Training-process diagnostics:**
- **GB:** per-round train and validation accuracy, log-loss, Brier, AUROC, and calibration slope,
  with the selected round marked.
- **RF:** OOB and validation metrics against the number of trees (1–500).
- **LR:**
  - `n_iter_` and final gradient norm, with no `ConvergenceWarning`;
  - the objective trajectory from fresh refits at `max_iter = 1…n_iter_`;
  - the regularization path over C.
- **All three:** learning curves against training size (10%–100%, grouped 5-fold).

**Generalization-gap table:** every metric in Section 7.1 on train, validation (Layer-2 CV
mean ± SD), and internal test, for each architecture and for F1 and F2.

## 12. Decision rules

These are applied to the Layer-2 primary contrasts. A claim counts as "supported" only if it holds
under Holm correction in both F1 and F2.

| Outcome | Criterion | Consequence for the manuscript |
|---|---|---|
| **(a) Robustness differs by architecture** | D(RF − GB) > 0 and supported in both prospective eras, **and** Section 8.1's architecture share is ≥ 50% | Keep the central claim at calibrated strength. Develop the mechanism with Sections 8.3–8.4. |
| **(b) Deployment calibration differs; drift does not** | A(RF − GB) supported in both eras, D not supported | Reframe: temporal drift is architecture-invariant, and between-architecture differences reflect development-time miscalibration. The title, abstract, and the "buffer" and pre-deployment-indicator sections change. The result of Section 8.2 decides the practical recommendation. |
| **(c) Attenuated** | A or D has the same sign as v1 but is supported in only one era or one predictor set, or the A point estimate is < 50% of v1 | Narrow the claims to the setting where they hold, with explicit uncertainty. |
| **(d) Not supported** | Neither A nor D is supported for RF − GB in either predictor set | Reframe around how leakage and validation design create apparent architecture effects (supported by S2 and S4), or withdraw. |

- All outcomes are judged on the **CAL** design (Section 4). The AYG (S5) and EST (S12) results are
  reported beside it. If AYG or EST contradicts the sign of a CAL conclusion, the strongest
  admissible outcome is (c), and the discrepancy is discussed as evidence about era
  misclassification.
- RF − LR contrasts are interpreted secondarily under the same rules.
- eICU is reported as replication or non-replication of whichever outcome holds in MIMIC.
- Any outcome other than (a) goes to the co-authors before the manuscript is rewritten.

## 13. Version history and deviations

| Date | Change | Results seen? |
|---|---|---|
| 2026-10-20 | v2 drafted after the editor's letter and the code audit | No |
| 2026-10-20 | Amended before commit with: estimand D (drift) as co-primary; CITL by offset; Van Calster hierarchy; co-primary F2 at a 24-h landmark; variance decomposition across the grid; development-time recalibration arm; mechanism measures; shift decomposition; 30-day mortality; COVID exclusion; eICU APACHE IVa benchmark, hospital meta-analysis, and leave-one-region-out; held-out test of the trigger rule; sample-size adequacy | No |
| 2026-10-20 | Amended before commit after the pipeline audit (D9–D12): CAL (admission in the anchor year) becomes the primary era definition and AYG (v1) the sensitivity S5; added EST eras (S12); the Charlson index is reimplemented (D9), and raw diagnosis counts are removed from the primary models (D12) in favor of `n_prior_adm` and `charlson_prior`; patient-level dependence stated correctly (D11) | No |
| 2026-10-20 | **Deviation DV-1 (Section 8.4).** The label-shift step (adjusting logits by the era-to-training log prevalence ratio, then recomputing the slope) cannot change the calibration slope, because a constant added to the predicted logit alters only the intercept. It is dropped for the slope. Replacement, applied to both calibration slope and CITL: the **covariate-shift component** is the metric on the internal test set reweighted to the target era's covariate distribution (domain classifier fitted on train rows vs era rows, applied to the held-out internal-test rows; importance weights clipped at the 1st and 99th percentiles; effective sample size reported) minus the unweighted internal-test metric; the **residual** is observed era metric minus the reweighted internal-test metric, attributed to concept shift (which includes any change in prevalence conditional on covariates). All other parts of Section 8.4 are unchanged. | No: only Layer-1 hyperparameter selection had been logged; no Section 8.4 analysis had been run |
| 2026-10-23 | **Addendum A1 (exploratory, post hoc; Sections 1–12 unchanged).** Reports bounded claims for the pre-registered RF–GB null; it does not alter any pre-registered analysis, contrast, family, or the Section 12 outcome (d). Full specification: `Bioengineering/plan/addendum-a1-computation-plan.md`, committed together with this row (git commit message begins `docs: register addendum A1`). **A1 analyses:** (i) slope bounds mapped to the risk scale, using each era's predicted-logit distribution; (ii) a certified-equivalence profile for slope and CITL contrasts (A and D; RF–GB, RF–LR, GB–LR; both prospective eras; F1 and F2), using the 90% percentile-bootstrap interval from the existing paired grouped bootstrap, with an intersection–union rule across eras and feature sets; (iii) a refit-noise placebo (10 pairs of the 5 Layer-1 algorithm seeds), a logit spike-in integrity check (delta = 0.00, 0.10, 0.19), and an analytic minimum detectable effect; (iv) a 2^4 defect factorial at Layer 1, F1 only (v1 hyperparameters, leaky `n_diagnoses_all`, anchor-year-group eras, patient-ungrouped split) with exact Shapley attribution and a v1-reproduction comparison; (v) eICU confirmation of the fixed-margin claims. **Margins and anchors, fixed before any A1 number is computed:** v1 absolute RF–GB gap 0.19 (A only; v1 drift gaps were +0.011 and +0.008, so no D anchor); risk-scale margins 1 pp headline, 0.5 and 2 pp sensitivity; CITL margin 0.05 logit headline (about 0.5 pp at 11% prevalence), 0.10 logit sensitivity; equivalence level 90%. **Interpretation rules** are pre-declared in the plan: "equivalent" is permitted only when the intersection–union test passes at a stated margin; a slope claim is limited to "v1-sized gap excluded" or "bounded by m*"; no claim beyond the three architecture families studied. No multiplicity correction is applied across A1 analyses; all are labelled exploratory. **Limits stated in advance:** the margins were chosen after the Layer-1 CITL point estimates were seen, so the stricter margin is the headline; v1's Charlson and `is_emergency` defects are not reproduced in the factorial, so any gap in the v1 reproduction is reported as unexplained; Layer 2 uses a single algorithm seed, so seed variance is outside its intervals. No existing output directory is written to. | **Yes, MIMIC-IV:** all Layer-2 slope contrasts (F1 and F2), Layer-1 metrics for both feature sets including CITL by architecture and era, the F1 secondary analyses (variance decomposition, mechanism, shift decomposition), Platt and isotonic recalibration, and the F1 slope contrasts of S2–S5. Exposure to the F2 results of S2–S5 and to any S6–S12 output was not established at registration and is treated as seen. **No, eICU:** the eICU contrasts have not been viewed by the author, and only file names and column headers were listed by Claude. They will not be opened until Tasks 1–10 of the plan are committed. |
| 2026-10-23 | **Addendum A1.1 (amendment to A1; exploratory).** Extends the A1 defect factorial (item iv) from F1 to F2 on the author's instruction, using the same four factors, cell definitions, Layer-1-only design and interpretation rules. F2 reuses the four existing pre-registered F2 runs (primary, S2, S4, S5) and adds twelve new cells under `outputs/rigor/factorial/F2/`. Also records that A1 Phases A and B (certified-equivalence profiles; placebo, spike-in and minimum detectable effect) were run for MIMIC F1 and F2 after registration at commit 0784ca4, and that their findings were presented to the author before this amendment, including heavy-tailed F2 absolute-slope draws traced to one outer fit (repeat 4, fold 3, which selected RF `max_features=sqrt`). Corrections to the A1 plan are listed in the Amendments section of `addendum-a1-computation-plan.md`. No anchor, margin or interpretation rule changed. | **Yes** for A1 Phases A and B (MIMIC, F1 and F2). **No** for the factorial: the F1 factorial cells were still running and no F1 or F2 factorial result had been viewed at the time of this amendment. **No** for eICU contrasts. |
| 2026-10-23 | **Phase D executed (Addendum A1 Task 11; exploratory, post hoc; Sections 1–12 unchanged).** The Task 6 pipeline was applied to the stored eICU fits with the frozen ANCHORS margins (runner commit `727e4f5`): Layer 2 patient-clustered paired draws (25 fits × 200 per fit) and a Layer 1 hospital-clustered slope view (1,000 draws; eICU `hospitalid` attached as the era groups from the cached cohort frame, row alignment asserted against the stored `subject_id`/outcome sequences before any output was written). Outputs: `outputs/rigor/addendum_a1/eICU_F{1,2}/` (slope and CITL equivalence, risk scale, descriptive CITL contrasts, per-fit ICI, Layer-1 hospital table, manifests) and `iut_summary_eicu.csv`; the MIMIC `iut_summary.csv` was left untouched. **This run ends the "No for eICU contrasts" status: eICU contrast values were first viewed here.** eICU results had **not** been viewed before A1 registration; the metadata-only pre-experiment of 2026-10-23 (committed at `9c84136`, before this run; `Bioengineering/plan/pre-experiment-phase-d-test.md`) read no contrast values (cohort counts, hospital structure, `logit_sd`, file layout only), and both Phase D manifests record this disclosure. Findings, reported as found with no anchor, margin, pair, or interpretation rule changed: (1) all 12 CITL cells (A and D, all three pairs, both feature sets) certify at the ±0.05 logit headline margin (worst m* 0.021) and trivially at ±0.10; (2) all risk-scale cells certify at the 1 pp headline margin (worst m* 0.0075); the 0.5 pp sensitivity margin fails for A:RF-GB (m* 0.0051) and A:RF-LR (m* 0.0075); (3) the v1-sized-gap exclusion holds for RF-GB (A) in both feature sets: 95% upper bounds 0.072 (F1) and 0.164 (F2), both below 0.19; (4) no pre-registered eICU contrast is Holm-supported (all p_holm ≥ 0.96), consistent with the MIMIC outcome (d); (5) the Layer 1 hospital-clustered RF-GB absolute slope gap is +0.088 (F1) and −0.084 (F2), i.e. it flips sign with the predictor set, which is itself evidence against a stable architecture effect; (6) no bootstrap draws were dropped in any cell (n_dropped = 0). | **Yes** — eICU contrast values were first viewed at this Phase D run (all previously unviewed eICU outputs, including the pre-registered `layer2_contrasts.csv` consulted for the 95% exclusion bounds, are covered by this row). |
| 2026-10-23 | **Addendum A1.2 (exploratory, post hoc; Sections 1–12, A1 and A1.1 unchanged).** Registers the Outlier and Influential-Observation Protocol (`Bioengineering/plan/outlier-protocol.md`, committed together with this row; git commit message begins `docs: register addendum A1.2`). The pre-registered primary results and intervals stay in the paper as computed; no data point and no outer fit is excluded. **Estimands:** T1, the single-run contrast (the pre-registered pooled interval), and T2, the expected contrast over training splits. **Analyses:** (i) fit-level influence for every slope and CITL contrast (RF–GB, RF–LR, GB–LR; A and D; MIMIC and eICU; F1 and F2; 72 cells): per-fit contrast values, modified z-score flag at 3.5 (median/MAD) with distinct flagged fits counted per database and feature set, a determinism check and cause label (E, P, unexplained) for any flagged fit, a T2 interval built from resampled fit means plus one test-sampling term (B = 10,000, seed 20261023 plus cell index in a fixed order; for estimand A validated against genuinely shared patient resamples, B = 500, tolerance 10% of width), a repeat-block sensitivity, median and 20% trimmed mean, leave-one-fit-out recomputation, and a between-fit versus test-sampling variance decomposition; (ii) a plausibility audit of clipped and missing vitals and laboratory values by variable, era and database (F1: range summaries only), with an era-differential flag at 2-fold and at least 20 clipped values; (iii) MIMIC F2 Layer-1 sensitivities S13a (no clipping), S13b (0.5th and 99.5th percentile clipping fitted on the Layer-1 training partition), S13c (values outside the a-priori bounds set to missing with an indicator); (iv) slope on the central 98% of the architecture-mean predicted logit on a common patient subset (evaluation-only, no refit), and the information share of the top 1% of observations; (v) leave-one-hospital-out and a studentized-deleted-residual flag at 3 for the eICU hospital meta-analysis. **Conclusion rule, fixed now:** a claim is worded at the strength of the least favorable of T1, T2a, the repeat-block bootstrap and the leave-one-out worst case; a claim that depends on one fit is not made; a defect found in a flagged fit leads to correction and a full rerun, never to dropping the fit. **Limits stated in advance:** the outlier fit (repeat 4, fold 3, which selected RF `max_features=sqrt`) and the F2 per-fit spread were seen before this protocol; the 25 fits are not independent; per-candidate inner cross-validation scores are not stored for Layer 2; T2 assumes perfectly correlated test-set sampling error across fits for A (conservative) and overstates it for D; the protocol cannot narrow the pre-registered T1 interval; S13 is MIMIC F2 only. | **Yes:** the pre-registered Layer-2 contrasts and A1 Phase A, B and D outputs (MIMIC and eICU, F1 and F2), the factorial results, per-fit summaries for the RF–GB absolute gap (mean, SD, extremes, kurtosis) including the outlier fit and its selected configuration, and the eICU hospital file schemas. **No:** modified z-scores for any other cell, T2 intervals, leave-one-out results, variance decomposition, the plausibility audit, S13, slope98 and leverage share, and hospital leave-one-out. |
| 2026-10-24 | **Addendum A1.3 (exploratory, post hoc; Sections 1–12, A1, A1.1 and A1.2 unchanged).** Registers S14, a random-forest capacity sweep on F2. The depth-matched sensitivity (S9b) showed a supported RF–GB slope contrast on F2 that the primary analysis does not show. A single-split check (not registered; seen before this row) found RF slope falling monotonically with depth. S14 repeats the full nested Layer-2 analysis with RF depth fixed at 3, 5, 7 and unlimited, GB tuned as in the primary analysis, LR omitted (it enters no contrast), and reports the A and D slope contrasts per depth with the primary run as the tuned-depth point. Interpretation rule: if the contrast is no longer supported at depth 7 or above, the S9b gap is reported as a capacity effect; otherwise it is reported as a limitation. Specs `S14_d3`, `S14_d5`, `S14_d7`, `S14_dNone` in `analysis/src/rigor/sensitivity.py`, run with `run_sensitivities.py --only ... --featuresets F2`. | Yes (S9b; single-split depth check) |
| 2026-10-24 | **S14 executed (Addendum A1.3; exploratory, post hoc).** Runner commit `bb662b4`, F2, nested Layer 2, RF depth fixed at 3, 5, 7 and unlimited, GB tuned as in the primary analysis. RF–GB absolute slope gap in 2017–19 / 2020–22: depth 3, 0.32 / 0.33 (both supported); depth 5, 0.18 / 0.18 (both supported); depth 7, 0.09 supported / 0.07 not supported (lower bound 0.000; upper bounds 0.18 and 0.17); unlimited, 0.04 / 0.00 (not supported); primary tuned depth 10, 0.04 / 0.00 (not supported). Drift contrasts were not supported at any depth. Under the interpretation rule in the A1.3 row the depth-7 result is mixed, so the S9b gap is reported as a limitation: RF–GB slope gaps are supported when RF is held below its tuned capacity, shrink at depth 7 and are absent at tuned depths. Claims remain restricted to tuned models. | Yes |
| 2026-10-24 | **Provenance and corrections (Addendum A1.2 follow-up; exploratory).** (i) The MIMIC F2 primary run was found stale (data hash `b3572acb`; current pipeline `099aa0ef`). It was regenerated from clean commit `585866e`; a second regeneration was bit-identical. Only the F2 primary was affected, and the Phase A/B F2 outputs, the F2 factorial and the A1.2 influence analyses were rerun from the regenerated run. No margin or anchor changed (era CITL differences ≤ 0.003). (ii) The statement in `outlier-protocol.md` that the shared-resample check overstates uncertainty for estimand D was wrong, because the internal test set is shared across fits; the text is corrected and the T2a validation now covers D (commit `581e7c9`): the T2a interval is wider than the shared-resample interval for D, as for A (widths 0.216 versus 0.178 in 2017–19 and 0.216 versus 0.175 in 2020–22), so it does not understate uncertainty. (iii) The T1 resampling stream now draws all four eras for MIMIC so that T1 reproduces the registered stream. (iv) The planned determinism check is replaced by the reproducibility canary. (v) The S13 baseline is a rerun of the primary (S13_0) with its selected hyperparameters pinned for all variants; the earlier unpinned S13b anomaly was GB tuning instability (near-tied validation log-loss, 76 versus 330 rounds), not outlier handling. (vi) All run manifests now record code commit, a dirty-code flag and input hashes, and the run scripts refuse uncommitted code. (vii) Sensitivities S6b, S9a/b, S10–S12 and S6a were run at commit `20a1a79`, S7 at `a5a4453` and S14 at `bb662b4`; the later commits add only a guard against a requested sensitivity running nothing (S7 had silently run no tasks) and new specifications. S6a used a MIMIC frame built from the database after the 20 October cache. (viii) The generalization-gap tables (train, validation, held-out and era metrics, F1 and F2) are produced by `run_gap_table.py` with a manifest. (ix) Results of all A1.2 outputs, the sensitivities and S14 were seen before this row. | Yes |
| 2026-10-24 | **Clarification of the leave-one-out column (Addendum A1.2; exploratory, post hoc; clarification made after the MIMIC F2 results were seen).** `outlier-protocol.md` Section 4 did not state the estimator under which the leave-one-out column is evaluated. The column is now evaluated within each estimator that passes in its own column, at the interval level of the claim (95% upper bounds for exclusion claims, 90% intervals for equivalence claims), and an estimator that fails in its own column is not counted again. Reason: under the alternative reading (column evaluated under T1) the second row of the table (T1 fails, T2 passes, leave-one-out passes) could not occur, because leave-one-out T1 bounds differ from T1 by about 0.001 or less in every 0.19-exclusion cell, and a T1 failure would be reported as dependence on a single fit although the T2 result does not depend on one fit. Effect: for the "0.19 is excluded" claim on slope (RF–GB, estimand A, six cells in MIMIC and eICU) the two readings differ only in the two MIMIC F2 cells. There the wording is "in expectation over training splits; a single run can exceed it (1 of 25 fits did: repeat 4, fold 3, contrast 0.35 in 2017–19 and 0.32 in 2020–22)" instead of no claim; the alternative reading is reported in the supplement. Leave-one-out bounds were stored at 95% only; the 90% bounds are added by recomputation from the stored predictions (no refitting, no change to any estimate or to the 95% outputs) and the claims ledger applies the rule to every claim. No anchor, margin, estimator or data handling changed. | Yes (MIMIC F2 slope contrasts and their leave-one-out bounds) |
| 2026-10-24 | **Corrections from the whole-branch review (exploratory; no anchor, margin, estimator or estimate changed).** An independent review of the branch (321bded..dc68a90) re-derived all 52 ledger rows without a discrepancy and found no leakage, and reported the following, now corrected in commits `1338e12`, `d6cb664`, `2b4c8bd`, `c51c370`. (i) **Ledger scope.** The claims ledger evaluated each feature set separately, although protocol Section 4 and the A1 plan require every cell across eras and feature sets to pass (intersection-union). The ledger now adds `all_featuresets` rows, which carry the protocol's scope; `per_featureset` rows remain as descriptive detail. Effect: in MIMIC, 8 of 13 claims that read "robustly" for F1 alone read "in expectation over training splits" (the 0.19 exclusion; CITL within 0.10 for RF-LR A and GB-LR D) or "bounded-by wording only" (five CITL claims at 0.05) once F2 is included; eICU is unchanged (13 of 13 robust). (ii) **Wording of k.** The text "(k of 25 fits did)" counted fits whose point contrast lies beyond the bound; it now reads "k of 25 fit-level point contrasts lie beyond the bound", and for k = 0 states that the interval exceeds the bound through sampling width (MIMIC F2, GB-LR drift, margin 0.10). (iii) **Provenance guards.** `code_provenance` and `assert_code_clean` now raise if git fails or returns no commit hash (they previously reported a clean state). `registration_commit` in manifests is now the commit that first introduced the Section 13 row (A1.2: `fe21d80`); earlier manifests recorded the last commit touching the plan file (for A1.2 the clarification `e813a9e`), so manifests under `outlier/` carry that older meaning and the leave-one-out, ledger and gap-table outputs were regenerated from clean commit `c51c370`. `write_manifest` takes named inputs and raises on two inputs with the same base name. (iv) **Checks.** The ledger now refuses to run if the recomputed influence tables differ from the existing ones in any column (none did); the gap-table manifest states that era standard deviations reflect fit-to-fit variation only. Tests now give the 95% and 90% columns different values, and the influence-runner guard tests fail if the registration guard is removed (checked by mutation). Regeneration changed no estimate: all existing influence columns, the 95% bounds and the gap table reproduce. **Open, not changed here:** a resume guard tying stored fits to the code and data hash that produced them, recording the dependency lock hash in manifests, validation of the T2a interval for CITL and for eICU (T2a is validated for MIMIC F2 slope only, and T2b is close to T2a rather than the conservative bound the protocol describes), and minor items listed in the review. | Yes (ledger wording for MIMIC; no estimate) |
| 2026-10-25 | **Addendum A1.4 (exploratory, post hoc; Sections 1–12 and A1–A1.3 unchanged).** Decomposes the calibration-in-the-large offset in 2017–19 and 2020–22 into a prevalence component and a remainder, from stored predictions, with no refitting. For each fit and architecture, the log-odds of every predicted risk is shifted by logit(prevalence of the era) − logit(outcome prevalence in that fit's training partition) (a prior-shift correction using the era's observed prevalence), and CITL is recomputed. A constant log-odds shift cannot change the calibration slope, whose intercept is free, so only CITL is reported. Run on the primary analysis and on S11 (2020–22 without admissions coded U07.1), F1 and F2, MIMIC only; intervals are the central 90% of the pooled paired grouped-bootstrap draws (25 fits × 200). **Declared before computing:** if the remainder in 2020–22 has a 90% interval within ±0.10 for all three architectures, the offset is described as consistent with a change in prevalence; if any architecture has a remainder beyond ±0.10 with an interval excluding 0, it is described as a calibration shift beyond prevalence; otherwise it is reported descriptively. No margin, anchor or estimator changes; code `analysis/src/rigor/prevalence.py`, runner `analysis/scripts/rigor/run_prevalence.py`. **Limits stated in advance:** the correction assumes a constant likelihood ratio across the shift, so it cannot separate a prevalence change from a case-mix change; it uses the evaluation labels' prevalence (a diagnostic, not a deployable correction); U07.1 is a diagnosis code assigned during or after the stay, so S11 is a sensitivity analysis, not a counterfactual; the 25 fits are not independent. | Yes (S11 Layer 1 CITL and prevalence; Layer 2 slope contrasts of the primary and S11 runs; back-of-envelope prevalence-shift arithmetic) |
| 2026-10-25 | **A1.4 executed (Addendum A1.4; exploratory, post hoc).** Runner commit `ecb87ba`, registered at `aa1d75c`; outputs `analysis/outputs/rigor/addendum_a1/prevalence/` (`citl_prior_shift.csv`, `classification.json`, manifest with 104 input hashes). 2020–22, means over 25 fits: the prevalence shift is 0.241 (F1) and 0.227 (F2) against raw CITL of 0.30–0.31 (F1) and 0.28–0.36 (F2). The remainder is 0.061–0.073 in F1 (all 90% intervals within ±0.10), 0.055 (RF) and 0.071 (GB) in F2, and 0.133 (interval 0.103–0.162) for LR in F2. Without U07.1 (S11) the shift falls to 0.133 (F1) and 0.099 (F2), and the remainder is 0.063–0.075 in F1 and 0.080 (RF), 0.091 (GB) and 0.165 (LR, 0.133–0.195) in F2. Under the declared rule the offset is consistent with a change in prevalence in F1 and beyond prevalence in F2, driven by LR alone. The 2017–19 classifications were computed by the script but the rule was declared for 2020–22 only, so they are descriptive. Also recorded: the primary pre-registered family contains the prospective eras only; sensitivity runs include 2008–10 and 2011–13 in a 16-contrast Holm family. In F1 the RF–GB absolute slope gap in those eras has positive point estimates in every run (0.10–0.28; 0.186 and 0.218 in the runs that leave those eras unchanged, S9a and S11), supported after Holm in some runs and not in others, with intervals that do not exclude 0.19 (for example 0.039–0.350); in F2 it is about 0 outside the capped-depth runs. Claims in the ledger concern the prospective eras only. No margin, anchor or estimator changed. | Yes (all values above; the retrospective-era contrasts of the sensitivity runs were read from stored outputs) |
| 2026-12-07 | **Addendum A2 (exploratory, post hoc; peer-review round 1 of bioengineering-4653958; Sections 1–12 and A1–A1.4 unchanged).** Analyses requested by the reviewers; no pre-registered analysis, contrast, family, margin, anchor or estimator changes, and no fit or observation is excluded from any primary estimate. **(i) S15, regularized F2 tree ensembles (Reviewer 1).** Full nested Layer-2 rerun of F2 (same folds, patients and resamples as the primary run) with a stricter random-forest grid (500 trees; depth ∈ {5, 7, 10}, no unlimited depth; minimum leaf size ∈ {100, 200, 400}; features per split ∈ {sqrt(p), p}; 18 configurations) and one-standard-error early stopping for gradient boosting on its primary grid (configuration still chosen by the minimum mean inner-CV log-loss; rounds = the first round whose mean inner-CV log-loss is within one standard error, across the inner folds, of the minimum; in the single-split layer the per-observation standard error of the validation log-loss is used); logistic regression as in the primary run. Spec `S15` in `analysis/src/rigor/sensitivity.py`, `_round_rule` in `analysis/src/rigor/tuning.py`. **Manipulation check, declared now:** the training-minus-held-out log-loss gap of RF and GB is reported for S15 and the primary run; if it does not shrink for both, the refit is reported as not having reduced overfitting. **Decision rule, declared now:** for the eight primary slope contrasts (RF–GB and RF–LR, A and D, 2017–19 and 2020–22; Holm within the eight) and the 0.19 exclusion for A:RF–GB (95% upper bounds of T1 and T2a), S15 is described as not altering the comparisons if no contrast changes Holm-support status and no 0.19 verdict changes; otherwise every change is reported and the corresponding main-text claim is qualified. CITL contrasts are reported descriptively. **(ii) Fit-exclusion sensitivity (Reviewer 1).** For the MIMIC F2 slope cells (RF–GB and RF–LR, A and D, prospective eras), T1 and T2a 95% and 90% bounds recomputed from the stored predictions and bootstrap draws with outer fit repeat 4, fold 3 omitted, using the A1.2 seeds; descriptive only; the fit stays in every reported estimate. **(iii) Threshold metrics in the training diagnostics (Reviewer 1).** Single-split GB per-round and RF per-tree curves (F1, F2, and S15 F2) add balanced accuracy, sensitivity and specificity at a threshold equal to the training-partition prevalence to the existing accuracy at 0.5; the accuracy of predicting survival for everyone is shown as the base-rate line. **(iv) Cohort characteristics and missingness by era (Reviewer 2).** Descriptive tables for the CAL F1 and F2 cohorts by era: age, sex, emergency admission, prior hospitalizations, Charlson index, first-day vitals, laboratory values and SOFA (F2), mortality, and the proportion missing for each predictor before imputation. **(v) Risk-stratum differences (Reviewer 2).** For each fit and prospective era, patients are grouped into deciles of the pair-mean predicted risk; reported per decile: mean absolute and signed between-architecture difference in predicted risk (RF–GB, RF–LR; mean over fits with the 2.5th–97.5th percentiles across fits), mean predicted versus observed mortality per architecture, and the displacement implied by the T1 and T2a 95% slope bounds for A:RF–GB within the top decile (centered at the mean logit of the whole era, as in A1 item (i)). Descriptive; no new claim of equivalence is made. Runner `analysis/scripts/rigor/run_review_r1.py` (items ii–v) and `run_sensitivities.py --only S15 --featuresets F2` (item i); outputs `analysis/outputs/rigor/review_r1/` and `analysis/outputs/rigor/sensitivity/S15_CAL_F2_hospital_expire_flag/`. **Limits stated in advance:** all A2 analyses are exploratory and unadjusted across items; the stricter grid and stopping rule were chosen after the primary F2 overfitting was seen; the one-SE rule uses three inner folds, so its standard error is imprecise; the 25 fits are not independent. | **Yes:** primary F2 train, held-out and era metrics (generalization-gap table), the single-split diagnostics in Supplementary Figures S1–S3 (including accuracy at 0.5 in the stored diagnostic files, not reported), the selected configurations of all 25 fits (RF always selected minimum leaf size 20), the per-fit contrasts and leave-one-out extremes of A1.2. **No:** any S15 output, balanced accuracy, sensitivity or specificity, the T1 and T2a bounds with repeat 4, fold 3 omitted, the cohort characteristics and missingness tables beyond the counts in Table 1, and the risk-stratum differences. |
| 2026-12-07 | **Addendum A2 executed (results; no change to Sections 1–12, A1–A1.4 or the A2 registration).** Runs at code commits `416f273`/`dfae750`/`9119f4f` with clean trees (manifests in the output folders). **(i) S15.** Manipulation check passed: train–held-out log-loss gap RF 0.050→0.016, GB 0.038→0.026 (held-out log-loss 0.271→0.276 and 0.273→0.276; held-out AUROC 0.801→0.791 and 0.796). RF selected depth 10, leaf 100 in all 25 fits (the least regularized S15 configuration); GB rounds mean 70 (26–135) vs 143 (54–299). Decision rule outcome: **S15 alters the comparisons.** A:RF–LR changed Holm status in both prospective eras (0.173, 95% 0.107–0.243; 0.131, 0.065–0.212; Holm p 0.002 within the eight), and the T1 0.19 verdict for A:RF–GB changed (upper bounds 0.182 and 0.154, previously 0.342 and 0.315); A:RF–GB, all D contrasts and the T2a verdict unchanged. Mechanism: both ensembles more underconfident (era slopes 1.18–1.24 vs 1.02–1.06). Reported in Results 3.5, Discussion 4.3, Limitations, Supplementary Note 16. **(ii)** Without repeat 4, fold 3: A:RF–GB T1 upper 0.342→0.113 and 0.315→0.078; T2a upper 0.087→0.065 and 0.051→0.029; A:RF–LR T1 upper 0.390→0.095 and 0.331→0.046; D unchanged in substance (Supplementary Note 15). **(iii)** Accuracy at 0.5 equals base-rate accuracy (F1 0.894 vs 0.894; F2 0.900–0.904 vs 0.899); validation balanced accuracy F1 0.62–0.63, F2 0.73–0.75 (training F2 0.78–0.83). Main-text Figure 2. **(iv)** Tables S3–S4; F2 missingness ≤1.9% per predictor and era; admission-time predictors complete. Count predictors summarized as share ≥1 and mean (medians are 0). **(v)** Highest-decile mean |RF–GB| difference F1 2.2–2.3 pp, F2 8.7–9.1 pp; |RF–LR| F2 10.5–10.6 pp; signed ≤3.5 pp. **Deviation:** top-decile displacement was computed at the registered 95% bounds and additionally at 90% (commit `9119f4f`); the manuscript quotes 90% (T1 F1 3.0/1.9, F2 6.5/4.5; T2a 2.0/0.9, 4.1/2.1 pp) to match the A1 risk-scale conversion used in the text; the 95% values are in `bound_displacement_F*.csv`. Claim changes (abstract and 4.1 'average' qualifier; S15 and high-risk qualifications) approved by the corresponding author (A.J.F., by phone, 2026-12-07). | Results of all A2 items. |
| 2026-12-16 | **Addendum A3 (post hoc; peer-review round 2 of bioengineering-4653958; Sections 1–12, A1–A1.4 and A2 unchanged).** Reviewer 1 asked that all models be retrained with grids and regularization that favour healthy training dynamics (smooth trajectories, small and stable train–validation gaps) over peak aggregate accuracy, and that such specifications be placed above higher-scoring ones. **Positioning (approved by the corresponding author, A.J.F., 2026-12-16):** A3 is reported in the main text beside the pre-registered primary analysis and is presented as the preferred specification for deployment; the primary analysis keeps its registered status, families and Holm adjustment, and no primary estimate is replaced or removed. **Grids** (`analysis/src/rigor/stable.py`, `a3_grids`): GB learning rate ∈ {0.01, 0.02}, depth ∈ {2, 3}, subsample ∈ {0.5, 0.8}, minimum leaf ∈ {100, 300}, up to 2,000 rounds with the S15 one-SE stopping rule (16 configurations); RF 500 trees, depth ∈ {3, 4, 5, 6, 8}, minimum leaf ∈ {200, 400, 800}, features per split ∈ {sqrt(p), 0.5p}, bootstrap fraction 0.5 (30 configurations); LR primary C grid. **Selection rule, declared now:** for each configuration, inner-CV (Layer 2) or fixed-validation (Layer 1) mean validation log-loss L, its standard error (across folds; per observation for a single split), the gap G = L minus the mean log-loss on the fitting rows (at the selected round for GB), and for GB the rise R of the mean validation curve above its minimum between the minimizing round and twice that round. A configuration is admissible if G ≤ 0.010 and (GB) R ≤ 0.002. Among admissible configurations, those with L within one SE of the lowest admissible L are kept and the smallest G is chosen; if none is admissible the smallest-G configuration is chosen and flagged. Calibration slope is never a selection criterion. **Scope:** MIMIC-IV F1 and F2, full Layer 1 and Layer 2 (same patients, splits, folds, seeds and bootstrap as the primary run), spec `A3` in `sensitivity.py` (`run_sensitivities.py --only A3 --featuresets F1,F2`); eICU F1 and F2 including APACHE benchmark, hospital-clustered contrasts and leave-one-region-out (`run_eicu.py --spec A3`, outputs `analysis/outputs/rigor/a3/`). **Diagnostics:** per-round GB and per-tree RF curves (log-loss, AUROC, accuracy at 0.5 with base-rate line, balanced accuracy, sensitivity and specificity at the training prevalence) on training and validation rows for primary, S15 and A3; LR convergence and regularization path; learning curves against training size; distribution of the train–held-out gap over the 25 outer fits (`run_review_r2.py`, outputs `analysis/outputs/rigor/review_r2/`). **Manipulation check, declared now:** A3 is described as achieving its aim only if the mean Layer-2 train–held-out log-loss gap is ≤ 0.010 for every architecture in both MIMIC feature sets; otherwise the shortfall is reported. **Decision rule, declared now (as A2):** for each MIMIC feature set, the eight primary slope contrasts (RF–GB and RF–LR, A and D, 2017–19 and 2020–22; Holm within the eight) and the 0.19 exclusion for A:RF–GB (95% upper bounds of T1 and T2a); A3 is described as not altering the comparisons if no contrast changes Holm-support status and no 0.19 verdict changes; otherwise every change is reported and the corresponding main-text claim is qualified. eICU contrasts are reported descriptively. **Predictions stated in advance:** F1 accuracy at 0.5 will remain at the base rate under any specification (limited signal in five admission-time predictors); boosted validation curves will reach their minimum later because of the lower learning rates. **Limits:** A3 is post hoc and its grids and thresholds were chosen after the primary, S15 and A2 diagnostic curves were seen; the 0.010 gap and 0.002 rise thresholds are judgment-based, not derived from data. | **Yes:** all primary, S15 and A2 outputs, including the single-split diagnostic curves. **No:** any A3 output. |
| 2026-12-16 | **Amendment A3.1 (correction of the A3 standard errors before any A3 estimate was computed).** The first A3 launch (code `a778e6e`) was stopped during MIMIC F1 Layer 1, before any Layer-2 fit, contrast or era metric existed. The three Layer-1 F1 selections in its log showed that the registered one-SE steps used unpaired standard errors (per-observation SE of a single validation loss on one split; fold-to-fold SE across three inner folds), which are wider than the whole F1 improvement over a constant prediction (about 0.017): GB stopped at round 1 (validation log-loss 0.3375, the constant prediction) and RF and LR moved to the most regularized configurations (RF depth 3, leaf 800, validation log-loss 0.328 vs 0.325 in the primary run; LR C = 0.01). This defeats the purpose of A3 (it selects underfitting, the failure Reviewer 1 raised for F1). **Correction:** both one-SE steps are paired. Rounds: the first round whose pooled per-row validation log-loss exceeds that at the pooled minimizing round by no more than one standard error of the per-row differences (rows pooled across the inner folds; the minimizing round is taken from the row-weighted pooled curve). Configurations: among admissible configurations, those whose per-row validation losses exceed those of the lowest-loss admissible configuration (same validation rows) by no more than one paired standard error are kept, and the smallest gap is chosen. Grids, the 0.010 gap and 0.002 rise thresholds, scope, manipulation check and decision rule are unchanged; S15 and its one-SE rule are unchanged. A regression test (`test_single_split_gb_does_not_select_the_constant_prediction`) fails under the unpaired rule (round 1) and passes under the paired rule (round 97 of a minimum at 261). Aborted outputs moved to `analysis/outputs/rigor/archive_stale/a3_aborted_unpaired_se/` and not used. | **Yes:** the three Layer-1 MIMIC F1 selections listed here (configuration, rounds, validation log-loss, gap). **No:** any other A3 output. |
| 2026-12-16 | **Addendum A3.2 (descriptive, exploratory; peer-review round 2; no test, no Holm family, no decision rule; Sections 1–12, A1–A3.1 unchanged).** Three analyses that address Reviewer 1's remaining questions. **(i) Capacity curves (is F1 limited by signal or by capacity?).** On the Layer-1 split of MIMIC F1 and F2, training and validation log-loss, AUROC, calibration slope, balanced accuracy at the training-prevalence threshold and accuracy at 0.5 across model capacity: GB (learning rate 0.02, subsample 0.8, minimum leaf 100) with depth ∈ {1, 2, 3, 4, 5, 6, 8}, each at its validation-minimizing round (up to 2,000) and at 2,000 rounds; RF (500 trees, features sqrt(p)) with depth ∈ {2, 3, 4, 6, 8, 12, none} × minimum leaf ∈ {1, 5, 20, 100, 400}. Read as: if validation loss does not improve as capacity increases while training loss falls, the limit is predictor signal, not capacity; this is set beside S7 (F1 plus first vitals and laboratory values) already reported. **(ii) Prediction distribution.** From stored Layer-2 predictions (primary, S15, A3), the share of predictions ≥ 0.5 and the 99th percentile and maximum of predicted risk, per architecture, feature set and evaluation set (held-out, internal test, each era); explains why accuracy at 0.5 equals the base rate. **(iii) Degradation under shift (Reviewer 1's hypothesis that better-trained models hold performance under shift).** Per outer fit, era minus held-out change in AUROC, log-loss, Brier score, calibration slope, CITL and balanced accuracy (threshold = training prevalence of that fit), for primary, S15 (F2), A3, and the development-time Platt-recalibrated primary and A3 arms; mean and 2.5th–97.5th percentiles over the 25 fits, and the fit-paired difference A3 minus primary in degradation with the same percentiles; MIMIC prospective and retrospective eras; eICU 2015 vs held-out for primary and A3 when the A3 eICU run is complete. No inference is drawn from the percentiles; they describe fit-to-fit variation only. Code `analysis/src/rigor/review_r2b.py`, runner `analysis/scripts/rigor/run_review_r2b.py`, outputs `analysis/outputs/rigor/review_r2/`. | **Yes:** mean held-out and era AUROC, CITL and calibration slope by architecture for primary, S15 and A3 (MIMIC), the Layer-1 F1 grid table (validation log-loss by configuration), and S7 held-out and 2020–22 AUROC. **No:** any capacity curve beyond the registered grids, prediction-share or degradation summary. |
| 2026-12-16 | **Amendment A3.2a (scope extension, descriptive).** The A3.2 (i) capacity curves are extended to eICU F1 and F2 on the eICU Layer-1 split with the same GB and RF grids and metrics; with about seven times the MIMIC development sample, eICU shows whether flexible models gain when more data are available. No other change. | **Yes:** eICU F1 A3.2 (ii) and (iii) outputs (A3 and primary held-out metrics, degradation in 2015 and prediction shares). **No:** any eICU capacity curve. |
| 2026-12-16 | **Amendment A3.2b (descriptive addition).** A3.2 (ii) also reports, for each fit, architecture and set, the observed event rate and the mean predicted risk among the 10% highest predictions of that fit, averaged over fits, to show whether a model with compressed predictions still separates the highest-risk patients. No other change. | **Yes:** the A3.2 (ii) outputs for MIMIC F1/F2 and eICU F1, and an informal look at observed mortality among the highest predictions. **No:** the stored quantity. |
| 2026-12-16 | **Results of A3/A3.1/A3.2 (recorded after all runs; outputs in `analysis/outputs/rigor/review_r2/`, `sensitivity/A3_*`, `a3/eICU_*`).** *Manipulation check:* mean held-out minus training log-loss gap at most 0.004 for every architecture in MIMIC-IV F1, eICU F1 and eICU F2, and for RF (0.004; primary 0.050) and LR in MIMIC-IV F2; GB in MIMIC-IV F2 0.012 (primary 0.038), so the registered check (all architectures, both MIMIC-IV feature sets, at most 0.010) is **not met** for one cell; reported as such. *Decision rule (MIMIC-IV):* A3 **alters the comparisons** in both feature sets: all four within-era (A) contrasts become Holm-supported (F1 RF-GB +0.278/+0.199, RF-LR +0.410/+0.303; F2 RF-GB +0.583/+0.654, RF-LR +0.628/+0.676; Holm p 0.002 each); no drift (D) contrast supported (smallest Holm p 0.189); the 95% T1/T2a intervals for A:RF-GB no longer exclude 0.19 (F2 intervals lie above it). The A3 RF is underconfident at development (held-out slope F1 1.40, F2 1.55 vs 1.12, 1.03) with lower F2 AUROC (0.772 vs 0.801); Platt recalibration removes all F2 A contrasts and leaves F1 A:RF-GB supported with negative sign (-0.086, -0.110). *eICU:* F1 no contrast changes status; F2 within-era RF-LR (2015) becomes supported (+0.059, Holm p 0.002; primary +0.003), A:RF-GB supported after Platt (-0.046); no eICU D contrast supported. *Predictions stated in advance:* F1 accuracy at 0.5 stays at the base rate (confirmed: no held-out F1 prediction reaches 0.5 under any specification); boosted validation curves reach their minimum later (confirmed: mean selected rounds 257 vs 70 in MIMIC-IV F1, 533 vs 143 in F2, 347 vs 83 in eICU F2). *A3.2 (descriptive):* capacity curves show validation loss lowest at the lowest capacity in MIMIC-IV F1 and both eICU sets and at high capacity in MIMIC-IV F2; no held-out F1 prediction reaches 0.5; A3 RF F2 top-decile observed 33.8% vs predicted 23.3% (primary 36.9%/36.0%); change from held-out to the last era is the same across specifications (largest mean fit-matched differences: AUROC 0.024, log-loss 0.008, CITL 0.035) except F2 RF slope (+0.179, 2.5-97.5th 0.019 to 0.314). *Reporting decision (authors, approved by A.J.F., 2026-12-16):* this supersedes the positioning in the A3 registration row (A3 "presented as the preferred specification for deployment"), because the A3 RF was less well calibrated and less discriminating at development and degraded no less under shift: A3 and the primary analysis are reported side by side, neither is ranked above the other, and the primary analysis keeps its registered status. | n/a (results row) |
| 2026-12-16 | **Deviation (omission) and completion: net benefit.** Section 7.1 lists net benefit at thresholds 0.05–0.50 (decision-curve analysis) per era, and the manuscript's Methods named it, but it was never computed or reported in any run; the omission was found while checking the plan against the revised paper. It is now computed descriptively from the stored Layer-2 predictions (no refit): for each outer fit, architecture and set (held-out, internal test, each era; eICU held-out, internal test and 2015), net benefit at thresholds 0.05, 0.10, …, 0.50 with treat-all and treat-none references, summarized as the mean and 2.5th–97.5th percentiles over the 25 fits, for the primary, S15 (MIMIC F2) and A3 specifications (`review_r2b.net_benefit_table`, outputs `review_r2/net_benefit_*.csv`). No test, contrast or decision rule is attached. | **Yes:** all primary, S15 and A3 outputs other than net benefit. **No:** any net-benefit value. |
| 2026-12-16 | **Clarification (descriptive): risk-scale value of the 95% single-realization limits.** The risk-scale bounds (A1) convert the 90% equivalence limit; the 95% T1 limits of Table 4 were reported only on the slope scale. For the within-era RF–GB contrasts (F1, F2; both prospective eras) the 95% T1 limits are converted with the same function (`rigor.addendum.risk_bound`, mean over the 25 fits of each fit's era predictions), together with the 0.19 gap as a check against Section 2.10 (`analysis/scripts/rigor/risk_scale_t1.py`, output `review_r2/risk_scale_t1.csv`). No test or decision rule. | **Yes:** the F2 values (computed once, interactively, before this row to check the conversion against Section 2.10). **No:** F1 values. |
| 2026-12-16 | **Results note (A3 drift bounds; reporting correction).** The A3 results row recorded the Holm status of the drift (D) contrasts; their bounds were not summarized. Under A3, no D contrast reached Holm significance (smallest adjusted p 0.189), but the RF–GB 0.19 drift gap was not excluded in F1 2017–19 (T1 upper 0.230) or in either F2 era (0.282, 0.358), and the F2 RF–LR D estimates were 0.207 and 0.255 (2020–22 T1 0.001 to 0.491), against 0.003 and −0.060 in the primary analysis; under S15 every D upper limit was ≤ 0.184. Draft text that called the temporal conclusion "unchanged" under A3 was corrected before submission to state that the absence of a supported drift contrast held under every specification while the bound did not carry over to A3. Likewise, the degradation comparison was corrected to report differences in both directions (F2 RF 2020–22, A3 minus primary: AUROC change +0.024, Platt log-loss change −0.008, slope change +0.179). Source: `review_r2/bounds_a3_*.csv`, `review_r1/s15_bounds_F2.csv`, `review_r2/a32_degradation_diff_MIMIC_F2.csv`. | Yes: all values in this row (reporting only; no new computation). |
| 2026-12-16 | **Clarification (descriptive): reference set of the drift contrast.** D is defined from the locked internal test set (Section 7.2), whose F2 calibration slopes are higher than the outer-fold held-out slopes. As a descriptive check, D for the primary specification is recomputed with the held-out data as reference, as the mean over the 25 fits of the per-fit change difference, from the A3.2 per-fit metrics (`analysis/scripts/rigor/drift_reference.py`, output `review_r2/drift_reference.csv`). No interval, test or decision rule; the registered D contrasts are unchanged. | **Yes:** the point values (computed once, interactively, from the same per-fit file before this row). |
