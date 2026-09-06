# mimic-calibration-drift

Analysis code for:

> Yu Y., Collaco B.G., Srinivasagam P., Malena C.R., Wood N.G., Forte A.J.
> **Model Architecture Substantially Moderates Calibration Robustness Under
> Temporal Shift in ICU Mortality Prediction.** *Bioengineering* (MDPI),
> submitted.

This repository contains the scripts used to build the cohort, train the
models, and produce every table and figure in the manuscript. It does
**not** contain any patient data — MIMIC-IV and eICU are credentialed,
de-identified datasets distributed by PhysioNet under a data use agreement,
and redistributing derived data outside that agreement is not permitted.

## Requirements

- Python 3.10+, with `psycopg2`, `pandas`, `numpy`, `scikit-learn`,
  `matplotlib`, `joblib` (see each script's imports; a `requirements.txt`
  is intentionally not pinned here — install what a script's traceback asks
  for).
- A local PostgreSQL instance loaded with:
  - **MIMIC-IV v2.2** — obtain from
    [physionet.org/content/mimiciv/2.2](https://physionet.org/content/mimiciv/2.2/)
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

## What each script does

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
