# mimic-calibration-drift

Analysis code, analysis plan, and result tables for:

> Yu Y., Collaco B.G., Malena C.R., Prabha S., Wood N.G., Forte A.J.
> **Model Architecture and Calibration Drift in ICU Mortality Prediction:
> Roles of Training Variability and Model Capacity.** *Bioengineering*
> (MDPI), submitted.

This repository contains the code used to build the cohorts, train the
models, and produce every table and figure in the manuscript and its
Supplementary Materials. It does **not** contain any patient data or
patient-level predictions: MIMIC-IV and eICU are credentialed, de-identified
datasets distributed by PhysioNet under a data use agreement, and
redistributing derived data outside that agreement is not permitted.

## Repository layout

| Path | Content |
|---|---|
| `analysis/src/rigor/` | Library: cohort construction, nested cross-validation, paired bootstrap, calibration metrics, equivalence bounds, influence and sensitivity analyses, claims ledger, run manifests |
| `analysis/scripts/rigor/` | Run scripts (one per analysis block) and the manuscript and supplement figure scripts |
| `analysis/tests/rigor/` | Test suite (`cd analysis && pytest tests/rigor`) |
| `analysis/outputs/rigor/` | Aggregate result tables, claims ledger, and run manifests (code commit and input hashes) as CSV and JSON. Stored model objects and predictions are omitted. |
| `Bioengineering/plan/` | The analysis plan and the dated addenda, in the form committed before the corresponding analyses were run |
| `scripts/`, `outputs/` | Scripts and tables from the earlier single-split analysis. They are retained for completeness and are not the basis of the reported results. |

The `rigor` code resolves paths relative to this layout (`analysis/` and
`Bioengineering/plan/`), so the directory structure should be kept intact.

## Reproducing the analysis

1. Load MIMIC-IV v3.1 and eICU-CRD v2.0 into PostgreSQL (see *Requirements*
   and *Setup* below), then `cp analysis/.env.example analysis/.env` and fill
   in the connection settings.
2. `cd analysis && uv sync`.
3. Run the scripts in `analysis/scripts/rigor/` (`run_mimic.py`,
   `run_eicu.py`, `run_secondary.py`, `run_sensitivities.py`,
   `run_factorial.py`, `run_addendum_a1.py`, `run_review_r1.py`, and the
   others) following the analysis plan. The stricter-regularization refit
   registered in addendum A2 (Section 13 of the plan) is
   `run_sensitivities.py --only S15 --featuresets F2`; `run_review_r1.py`
   then produces the other A2 analyses (cohort characteristics and
   missingness by era, threshold diagnostics, risk-decile differences, the
   fit-exclusion sensitivity) and the S15 contrasts. The dynamics-constrained
   retraining registered in addenda A3 and A3.1 is `run_review_r2.py`
   (MIMIC-IV and eICU, both feature sets); the descriptive analyses of
   addenda A3.2, A3.2a and A3.2b (capacity curves, prediction distribution,
   change under shift) and the net benefit recorded in Section 13 are
   `run_review_r2b.py`. Each run checks that its addendum is committed and
   the code is clean, and writes a manifest with the code commit and input
   hashes.
4. Regenerate the figures with `manuscript_figures.py`,
   `review_figures.py`, `supplement_figures.py`, and `review_r2_figures.py`;
   `review_r2_supp.py` writes Supplementary Tables S8–S12 and Figure S4.

The tables in `analysis/outputs/rigor/` allow every reported number to be
checked without database access.

## Requirements

- Python 3.10+. For the `rigor` pipeline, `cd analysis && uv sync` installs
  the pinned environment from `analysis/uv.lock`. The earlier scripts in
  `scripts/` use `psycopg2`, `pandas`, `numpy`, `scikit-learn`,
  `matplotlib`, and `joblib`.
- A local PostgreSQL instance loaded with:
  - **MIMIC-IV v3.1** — obtain from
    [physionet.org/content/mimiciv/3.1](https://physionet.org/content/mimiciv/3.1/)
    after completing the required training and data use agreement.
  - **eICU Collaborative Research Database v2.0** — obtain from
    [physionet.org/content/eicu-crd/2.0](https://physionet.org/content/eicu-crd/2.0/)
    under the same kind of agreement. `scripts/load_eicu_db.py` loads the
    raw CSVs into Postgres for you.

## Setup

```bash
cp .env.example .env   # then fill in MIMIC_DB_PASSWORD and EICU_RAW_DATA_DIR
export $(grep -v '^#' .env | xargs)

# one-time: load eICU into Postgres (MIMIC-IV is assumed already loaded
# into a `mimiciv` database on the same server)
python scripts/load_eicu_db.py
```

## What each earlier-analysis script does

| Script | Produces |
|---|---|
| `mimic_rigorous_analysis.py` | Core pipeline: cohort construction, model training, per-era AUROC/calibration slope/intercept/ECE with bootstrap CIs. Ground-truth metrics for the main architecture-comparison table. |
| `add_calibration_cis.py` | Adds bootstrap CIs to `mimic_rigorous_results.csv`. |
| `supplementary_analyses.py` | Produces `multi_model_comparison.csv` (Random Forest / Logistic Regression / Gradient Boosting compared across eras). |
| `arch_comparison_figure.py` | Figure: calibration slope and AUROC by architecture and era. |
| `extended_arch_analysis.py` | Adds XGBoost, adaptive-ECE, and COVID-period confound checks. |
| `depth_matched_sensitivity.py` | Depth-matched RF/GB sensitivity analysis (rules out tree depth as a confound). |
| `enhanced_model.py` | Basic (4-feature) vs. augmented (11-feature) Random Forest comparison — tests whether feature richness mitigates drift. |
| `contemporaneous_recal.py` | Platt-scaling recalibration experiment. |
| `option_a_architecture_analysis.py` | Architecture-by-recalibration comparisons feeding the paper's central claim. |
| `mimic_clinical_impact.py` | Risk-threshold decision-impact analysis (>15%/>20% predicted-risk thresholds). |
| `mimic_plots.py` | Figures: AUROC forest plot, calibration curves, calibration-slope timeline. |
| `deployment_paradigm_figure.py` | Conceptual two-phase deployment-governance figure. |
| `eicu_architecture_replication.py` | External replication of the architecture-comparison finding in eICU (208 US hospitals). |
| `load_eicu_db.py` | Infrastructure: loads the eICU raw CSVs into Postgres. |

## `outputs/`

Pre-computed result tables (aggregate statistics only — no patient-level
rows) so the figures/tables can be regenerated or spot-checked without a
live database connection. Regenerate any of them from scratch by re-running
the corresponding script above against your own database.

## Data availability

MIMIC-IV and eICU require independent, credentialed access via PhysioNet;
this repository does not and cannot bundle that data. See the manuscript's
Data Availability Statement for details.

## License

Code is provided for reproducibility of the associated manuscript. See the
manuscript for citation information.
