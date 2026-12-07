# Pre-Experiment Test: Addendum A1 Phase D (eICU) Feasibility

**Date conducted:** 2026-10-23 (afternoon)
**Verdict:** **GO** — formal Phase D is feasible on all four axes (inputs, precision, runtime, machinery) and is expected to produce *certifiable* bounded claims at the frozen A1 margins, not an inconclusive null.
**Status of this document:** record of a **pre-experiment** (feasibility audit). It is **not** a registered analysis, it did not modify `revised-analysis-plan-v2.md` or `addendum-a1-computation-plan.md`, it froze no new anchors or interpretation rules, and it wrote nothing to any pre-registered output directory. See Section 2 for the integrity design and Section 13 for what this document is not.

**Question answered:** *Should we formally conduct Phase D (Task 11 of Addendum A1: eICU confirmation of the fixed-margin claims)?* Phase D is the first point at which eICU contrast values may be displayed; its scientific value depends on (i) the inputs supporting the analysis, (ii) eICU's precision being sufficient to certify at the frozen margins, (iii) acceptable runtime, and (iv) the machinery running correctly on the eICU output layout.

---

## 1. Context

Addendum A1 (registered 2026-10-23, commit `0784ca4`; amended A1.1, commit `f19cf76`) pre-registered bounded-null analyses for the RF–GB calibration null. Phases A and B ran on MIMIC (F1/F2). Phase D (Task 11) applies the Phase A pipeline with margins from `ANCHORS` unchanged to the stored eICU outputs:

- Layer 2 patient-clustered draws via `draw_table`;
- Layer 1 hospital-clustered draws via `layer1_draw_table` with hospital ids as groups;
- outputs to `outputs/rigor/addendum_a1/eICU_F{1,2}/`;
- the manifest must state whether eICU results had been viewed before A1 was registered.

The binding constraint on Phase D's design is the A1 global rule: **eICU contrast values stay unread until Phase D proper.** A pre-experiment that peeked at contrast values would destroy the out-of-sample status of the frozen margins: a bad peek followed by skipping Phase D is selective suppression; a good peek converts confirmation into post hoc rationalization. The Section 13 row "Results seen: … **No** for eICU contrasts" must remain true. The pre-experiment was therefore designed to be **blind**: it answers the go/no-go question using only cohort-level metadata, file structure, analytic power calculation, and synthetic-data smoke tests.

The MIMIC-era 2026-10-23 pre-registered outcome is (d) (plan Section 12), so Phase D's role in the manuscript is confirmation of the *bounded* claims ("v1-sized gap excluded", CITL equivalence at ±0.05/±0.10 logit, risk-scale ≤1 pp), not of a positive architecture effect.

---

## 2. Integrity design (what preserves the blindness constraint)

### 2.1 Explicit read / not-read log

| Category | Read | Not read (enforced how) |
|---|---|---|
| eICU output files | Directory listings; CSV **headers only** (`head -1`) | Data rows of `layer*_contrasts*.csv`, `hospital_*.csv`, `loro_contrasts.csv` (never opened beyond header) |
| eICU fit metrics | `n`, `prevalence`, `logit_sd`, `arch`, `set`, `repeat`, `fold` columns of `layer1_metrics.csv` / `layer2_fit_metrics.csv` via pandas `usecols`, with an assertion that the loaded columns are within the allowed set | `slope`, `citl`, `mean_pred`, `auroc`, `ici`, `ece`, `ece_quantile`, `brier`, `log_loss`, `accuracy` columns (excluded by `usecols`; these reveal per-architecture calibration, from which contrasts are computable) |
| eICU stored objects | `layer1.pkl` **structure only**: set names, array lengths, event counts, group counts/dtypes, `subject_id`/`y` sequence equality against a rebuilt task | Any prediction array value; `preds`/`seed_preds`/`cal` contents were never printed or summarized |
| eICU cohort data | Cached `outputs/rigor_cache/eicu_frame.pkl` (cohort columns only: ids, hospitalid, year, mortality, offsets, flags) and the workstation PostgreSQL database `eicu` (tables `eicu_crd.patient`, `eicu_crd.hospital`; 200,859 and 208 rows) | Nothing model-related exists in these sources |
| MIMIC data | `addendum_a1/F{1,2}/mde.csv`, `slope_equivalence.csv`, `citl_equivalence.csv`; `CAL_F*/layer2_fit_metrics.csv` (full read) | All of these are already exposed per the Section 13 rows for A1 Phases A/B ("Results seen: Yes for MIMIC"); nothing new was learned about MIMIC |
| Repository state | Read-only access; code copied to the sandbox and imported from there | No file in the repository was modified; no output directory written; nothing committed |

`logit_sd` is a prediction-*spread* quantity with no outcome linkage: it cannot reveal a calibration slope or a contrast. It was read because the risk-scale projection depends on the logit distribution. Event counts and prevalence are architecture-invariant cohort facts. These are the only prediction-adjacent quantities read.

### 2.2 Consequence

The Section 13 statement "Results seen: **No** for eICU contrasts" remains true after the pre-experiment. Phase D retains its confirmatory status. **Recommendation:** when Phase D runs, its `manifest.json` should disclose this pre-experiment (path to this document; "metadata-only, no contrast values read"). Committing this document to git before Phase D runs time-stamps the blindness claim.

---

## 3. Environment and reproducibility

| Item | Value |
|---|---|
| Date | 2026-10-23 |
| Repository HEAD at test time | `95bf92b` (2026-10-23 12:03:28 −0400) |
| A1 registration commits | A1 `0784ca4`; A1.1 `f19cf76` (governance guard returns `f19cf764533a` for the plan file) |
| Sandbox | `~/tmp/a1-phase-d-pre/` with `src/` (copy of `analysis/src/rigor`), `scripts/` (three scripts), `results/`, `GO_NOGO_MEMO.md` |
| Python | `analysis/.venv` (Python 3.11), invoked as `PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 .venv/bin/python scripts/…` from the sandbox; rigor modules imported from the **sandbox copy**, never executed against real eICU predictions |
| Database | Workstation PostgreSQL at 192.168.1.249, database `eicu`, schema `eicu_crd` (credentials via `analysis/.env`; not recorded here) |
| eICU DB tables used | `eicu_crd.patient` (200,859 rows), `eicu_crd.hospital` (208 rows) |

Sandbox artifacts and SHA-256 hashes are listed in Section 12. The three scripts are self-contained and re-runnable; the methods they implement are specified in Sections 4–7.

---

## 4. Step 1 — Readiness audit

**Method:** directory listings, CSV headers, file-existence checks, and reading the rigor source code (`config.py`, `evaluate.py`, `addendum.py`, `layer1.py`, `layer2.py`, `bootstrap.py`, `metrics.py`, `equivalence.py`, `riskscale.py`, `governance.py`, `cohort_eicu.py`, `eicu_extras.py`, `run_eicu.py`, `run_addendum_a1.py`).

**Findings:**

1. **Inputs complete.** `outputs/rigor/eICU_F1/` and `eICU_F2/` each contain 25 fit pickles (`fits/fit_r*_k*.pkl`), `layer1.pkl`, and all pre-registered CSVs (headers inspected: `layer2_contrasts.csv`, `layer1_contrasts_{patient,hospital}_clustered.csv`, `hospital_slopes.csv`, `hospital_meta.csv`, `apache_benchmark.csv`, `loro_contrasts.csv`, `layer2_fit_metrics{,_platt,_iso}.csv`, `layer1_metrics.csv`, `layer2_selected.csv`, `run_metadata.json`).
2. **A1 ordering satisfied.** All 24 factorial cells (12 F1 + 12 F2 under `outputs/rigor/factorial/`) have `layer1.pkl`, and the Task 10 summaries exist (`addendum_a1/F{1,2}/factorial/{factorial_cells,shapley,shapley_stability,v1_reproduction}.csv`). Tasks 1–10 are committed. Phase D is formally unblocked.
3. **Phase D code does not exist yet.** `run_addendum_a1.py --phase` accepts only `A` and `B`; `addendum.py` has `run_phase_a`/`run_phase_b` but no `run_phase_d`. The MIMIC-specific loader `_load()` hardcodes `ERAS.tests` set names; eICU needs `["internal_test", "2015"]`.
4. **eICU naming and grouping.** Stored sets are `train`, `val`, `internal_test`, `2015`. Groups are `uniquepid` strings (object dtype) — `GroupResampler` handles this via stable argsort (verified in the smoke test). The era name is the string `"2015"`.
5. **Hospital ids are not stored** in `layer1.pkl` (`SetData` holds only `y` and patient `groups`). Phase D must rebuild the task to attach `hospitalid`, exactly as the pre-registered `run_eicu.py` does via `sets_with_hospital_groups()`.
6. **Row alignment verified (critical for hospital clustering).** A task rebuilt from the cached frame (`build_eicu_frame(cache=outputs/rigor_cache/eicu_frame.pkl)` + `build_eicu_task`) reproduces the stored `subject_id` and `y` sequences **exactly** (both feature sets; both `internal_test` and `2015`). Phase D can therefore attach hospital ids to the stored era rows with certainty.
7. **Cache matches the database.** An independent SQL replication of the cohort (Section 5.1) against the workstation DB returns identical counts to the cached frame (no mismatches). The cache is the frozen source the stored runs were built from, so alignment against it is what matters for Phase D; DB equality rules out a stale cache.

---

## 5. Step 2 — Blind metadata extraction

### 5.1 Cohort replication (cache and DB)

The cohort SQL replicates `cohort_eicu.py` exactly: `unitvisitnumber = 1`, `hospitaldischargestatus IN ('Alive','Expired')`, age parsed with `'> 89' → 90` and non-numeric → NULL, adults only; F2 adds the 24-h landmark (`unitdischargeoffset ≥ 1440`); development year 2014, temporal test year 2015; patients appearing in both years (5,397 unique pids, computed on the F1 frame) excluded from the 2015 test. Counts from cache and DB agree exactly.

| Feature set | Role | n | Deaths | Prevalence | Unique patients |
|---|---|---|---|---|---|
| F1 | dev 2014 | 75,091 | 6,651 | 8.86% | 66,082 |
| F1 | test 2015 (post-exclusion) | 73,736 | 6,577 | 8.92% | 65,854 |
| F1 | test 2015 (pre-exclusion) | 81,375 | 7,187 | 8.83% | 71,251 |
| F2 | dev 2014 | 52,222 | 4,642 | 8.89% | 47,040 |
| F2 | test 2015 (post-exclusion) | 51,564 | 4,519 | 8.76% | 47,051 |
| F2 | test 2015 (pre-exclusion) | 56,996 | 4,952 | 8.69% | 51,201 |

Stored split sizes (`layer1.pkl`): F1 train 52,566 / val 11,263 / internal_test 11,262; F2 train 36,555 / val 7,834 / internal_test 7,833. Era sizes are 4.5–6.5× the MIMIC CAL eras (~8,800–11,500).

### 5.2 Hospital structure (2015 test set) and clustering inflation

Per-hospital (n, deaths) → one-way ANOVA ICC for mortality and the cluster design effect:

| Quantity | F1 | F2 |
|---|---|---|
| Hospitals | 200 | 199 |
| Mean / median / max admissions per hospital | 368.7 / 237 / 2,465 | 259.1 / 158 / 1,954 |
| n0 (effective cluster size) | 366.4 | 257.3 |
| ICC (mortality) | 0.0127 | 0.0125 |
| Design effect 1+(n0−1)·ICC | 5.63 | 4.20 |
| **SE ratio, hospital- vs patient-clustered** | **2.37** | **2.05** |
| Hospitals with ≥100 admissions and ≥20 deaths | 94 | 69 |

### 5.3 Prediction-spread metadata (usecols-enforced)

Mean predicted-logit SD by architecture (2015 era; ranges across fits/architectures in parentheses):

| Feature set | RF | LR | GB | Range |
|---|---|---|---|---|
| F1 (Layer 2) | 0.530 | 0.504 | 0.529 | 0.477–0.556 |
| F2 (Layer 2) | 0.591 | 0.589 | 0.543 | 0.468–0.647 |
| F1 (Layer 1) | 0.481 | 0.495 | 0.537 | — |
| F2 (Layer 1) | 0.617 | 0.583 | 0.549 | — |

Internal-test values are similar (F1 0.479–0.559; F2 0.474–0.654). eICU logits are **narrow** (SD ≈ 0.5) compared with MIMIC; this inflates slope SEs slightly but strongly mutes risk-scale displacement (Section 6.4).

Cross-checks: a single `n` per set in all fit-metrics files; `prevalence` matches cohort deaths/n exactly; stored internal-test/era sizes match Section 5.1.

---

## 6. Step 3 — Precision projection against the frozen margins

### 6.1 Analytic machinery

Asymptotic SEs for logistic recalibration. For x = logit(p) ~ N(x̄, s_x), y ~ Bernoulli(expit(a + b·x)), the per-observation information for the (intercept, slope) model is computed by 161-node Gauss–Hermite quadrature over the logit distribution:

- I = E[w·(1,x)(1,x)ᵀ] with w = μ(1−μ), μ = expit(a+b·x);
- SE(slope) = sqrt([n·I]⁻¹₂₂);
- SE(CITL) = sqrt(1/(n·E[w])) (offset model: intercept only).

Contrast SEs across two architectures are √(SE_a² + SE_b²) unpaired; paired sampling is unpaired·√(1−ρ) with ρ the effective prediction-correlation credit.

### 6.2 MIMIC calibration of the machinery (validation + decomposition)

Using already-exposed MIMIC outputs: observed pooled-draw SDs (`mde.csv` for slope; the 90% percentile interval of `citl_equivalence.csv` for CITL), and between-fit SDs computed as the SD across the 25 outer fits of the per-fit contrast (from `CAL_F*/layer2_fit_metrics.csv`). Implied sampling SD = √(obs² − between²).

RF–GB decomposition (both prospective eras):

| fs | metric | estimand | obs SD | between-fit SD | implied sampling SD |
|---|---|---|---|---|---|
| F1 | slope | A | 0.060 / 0.054 | 0.059 / 0.052 | 0.015 / 0.015 |
| F1 | slope | D | 0.068 / 0.065 | 0.039 / 0.032 | 0.056 / 0.057 |
| F1 | citl | A | 0.005 / 0.005 | 0.006 / 0.005 | 0.000 / 0.001 |
| F1 | citl | D | 0.006 / 0.006 | 0.004 / 0.003 | 0.005 / 0.005 |
| F2 | slope | A | 0.078 / 0.085 | 0.077 / 0.084 | 0.011 / 0.004 |
| F2 | slope | D | 0.064 / 0.067 | 0.034 / 0.038 | 0.054 / 0.055 |
| F2 | citl | A | 0.018 / 0.018 | 0.018 / 0.017 | 0.000 / 0.007 |
| F2 | citl | D | 0.022 / 0.023 | 0.013 / 0.015 | 0.018 / 0.018 |

Reading: MIMIC's A-estimand spread is **between-fit dominated** (split instability), consistent with the plan's statement that Layer-2 intervals reflect split and fit variation. For D, the between component is smaller (the internal test is shared across fits) and the implied sampling component is dominated by the small MIMIC internal test (n ≈ 1,500–1,700). This is the structural reason MIMIC could not certify tight margins — and why eICU (6× eras, 7× training data, and a much larger internal test of 11.3k/7.8k) can.

**Effective pairing correlation** ρ_eff = 1 − (sampling/unpaired)², computed per cell with MIMIC's actual per-architecture (a, b, x̄, s_x): median **0.952** (n = 38 cells; CITL cells mean 0.927, n = 22; slope cells mean 0.722, n = 16; p10 = 0.638, p90 = 0.995). The median transfers to eICU.

### 6.3 Projection scenarios

eICU inputs: n (Section 5.1), prevalence, per-architecture logit SD (Section 5.3), neutral calibration a = 0, b = 1 (blind by design) with a b-grid {0.8, 1.0, 1.3}; x̄ = logit(prevalence). Between-fit SD taken from MIMIC (mean across eras per pair/estimand) and scaled by the √(train-n ratio): F1 √(7,580/51,063) = 0.385; F2 √(6,102/35,511) = 0.415 (MIMIC Layer-2 train n estimated as internal_n/0.15×0.68; eICU as 0.8×(dev − internal)).

| Scenario | Sampling | Between-fit |
|---|---|---|
| optimistic | paired, ρ_eff (capped 0.95) | 0 |
| central | paired, ρ_eff | MIMIC × √(train-n ratio) |
| conservative | unpaired (ρ = 0) | MIMIC, unscaled |

m* = 1.645 × SD_total (the 90% percentile bound the equivalence machinery certifies).

### 6.4 Projected results (RF–GB, b = 1.0)

| fs | estimand | scenario | m*\_slope | m*\_citl | risk at m* | max est for v1-exclusion | CITL ≤0.05 | CITL ≤0.10 | risk ≤1 pp |
|---|---|---|---|---|---|---|---|---|---|
| F1 | A | optimistic | 0.0126 | 0.0065 | 0.0005 | +0.177 | pass | pass | pass |
| F1 | A | central | 0.0373 | 0.0072 | 0.0014 | +0.153 | pass | pass | pass |
| F1 | A | conservative | 0.1073 | 0.0304 | 0.0042 | +0.083 | pass | pass | pass |
| F1 | D | central | 0.0408 | 0.0177 | 0.0016 | +0.149 | pass | pass | pass |
| F1 | D | conservative | 0.1659 | 0.0802 | 0.0065 | +0.024 | **fail** | pass | pass |
| F2 | A | central | 0.0567 | 0.0141 | 0.0025 | +0.133 | pass | pass | pass |
| F2 | A | conservative | 0.1471 | 0.0451 | 0.0065 | +0.043 | pass | pass | pass |
| F2 | D | central | 0.0455 | 0.0231 | 0.0020 | +0.145 | pass | pass | pass |
| F2 | D | conservative | 0.1852 | 0.0989 | 0.0082 | +0.005 | **fail** | pass | pass |

("max est for v1-exclusion" = the largest positive point estimate at which the 95% upper bound still falls below the 0.19 v1 anchor; optimistic rows omitted for D where close to central.)

**Worst-cell (intersection–union) view, central scenario, b = 1.0, all pairs:**

| pair | estimand | max m*\_citl | max m*\_slope | max risk | CITL ≤0.05 | risk ≤1 pp |
|---|---|---|---|---|---|---|
| RF–GB | A | 0.0141 | 0.0567 | 0.0025 | pass | pass |
| RF–GB | D | 0.0231 | 0.0455 | 0.0020 | pass | pass |
| RF–LR | A | 0.0114 | 0.0544 | 0.0024 | pass | pass |
| RF–LR | D | 0.0222 | 0.0412 | 0.0018 | pass | pass |
| GB–LR | A | 0.0129 | 0.0326 | 0.0013 | pass | pass |
| GB–LR | D | 0.0225 | 0.0434 | 0.0019 | pass | pass |

**Layer-1 single-fit projection (A, RF–GB, b = 1.0; sampling only, ρ_eff):**

| fs | m*\_slope patient | m*\_citl patient | m*\_slope hospital | m*\_citl hospital |
|---|---|---|---|---|
| F1 | 0.0124 | 0.0064 | 0.0294 | 0.0152 |
| F2 | 0.0140 | 0.0077 | 0.0287 | 0.0157 |

Even hospital-clustered Layer-1 draws certify CITL at ±0.05 with ~3× headroom.

**Sensitivity to the unknown true calibration slope b:** central m*\_citl moves only 0.0064 → 0.0089 (F1) and 0.0135 → 0.0154 (F2) across b ∈ {0.8, 1.0, 1.3}; m*\_slope similarly stable. The projections are robust to the neutral-calibration assumption.

### 6.5 Interpretation

1. **CITL equivalence at ±0.05 logit (headline margin):** central m* = 0.007–0.023 across all pairs and estimands — 2–7× headroom. Only the deliberately pessimistic conservative D-cells (unscaled MIMIC between-fit despite 7× training data) exceed 0.05, and those still certify at the ±0.10 sensitivity margin.
2. **Slope "v1-sized gap excluded":** with central SDs, the 95% upper bound stays below 0.19 even for point estimates as large as +0.13…+0.15 (the MIMIC revised A:RF–GB estimates were ≈ 0.015–0.067, so the realistic headroom is large).
3. **Risk-scale ≤1 pp:** passes in every scenario including conservative (max 0.0082), because narrow eICU logits (SD ≈ 0.5) translate slope differences into small risk displacements. This is the safest claim.
4. Why eICU succeeds where MIMIC failed: MIMIC's interval width is between-fit dominated, and between-fit spread shrinks with training size (7,580 → 51,063 for F1); eICU additionally has a 7× larger internal test, which specifically relaxes the D estimand.

---

## 7. Step 4 — Machinery smoke test and runtime extrapolation

**Method:** synthetic `FitPreds` (3 fits) and `SetData` at real eICU sizes, with planted null calibration (a = 0, b = 1), per-architecture logit SDs matched to Section 5.3, correlated predictions across architectures (shared latent signal, ρ ≈ 0.95), string patient ids with ~12% repeat admissions (as in the real frame), and 200 synthetic hospitals. The exact Phase D code path was exercised: `draw_table` (slope and CITL) → `contrast_draws` → `equivalence_table` → `iut_pass`, plus `layer1_draw_table` with patient and hospital groups, plus the governance guard.

**Correctness checks (all passed):**
- governance guard passes against the committed plan (`f19cf764533a`);
- era name `"2015"`, string groups, and hospital groups flow correctly through the paired grouped bootstrap, contrasts, equivalence, and IUT;
- planted-null synthetic m* are small and sane (CITL 0.002–0.024; slope 0.012–0.098 with only 3×25 = 75 pooled draws — wider than the real run's 5,000 draws due to percentile noise, as expected);
- IUT pass/fail logic behaves correctly.

**Timings and extrapolation (25 fits × 200 draws Layer 2; 1,000 draws Layer 1 both clusterings):**

| Quantity | F1 | F2 |
|---|---|---|
| ms per fit-draw (slope / CITL) | 17.7 / 9.4 | 12.5 / 7.0 |
| Layer-2 slope extrapolated | 1.5 min | 1.0 min |
| Layer-2 CITL extrapolated | 0.8 min | 0.6 min |
| Layer-1 patient-clustered (1,000 draws) | 0.3 min | 0.2 min |
| Layer-1 hospital-clustered (1,000 draws) | 0.3 min | 0.2 min |
| **Total both feature sets** | **5.6 min** | **4.1 min** |

**≈ 10 minutes total on the laptop.** No workstation needed for Phase D itself.

---

## 8. Verdict

**GO.** Formal Phase D should be conducted. All four feasibility axes pass:

1. **Inputs** — complete, aligned, and validated against an independent DB replication;
2. **Precision** — all three frozen-margin claims certify centrally with 2–20× headroom; even the conservative scenario certifies CITL-A at ±0.05 and everything else at the pre-registered sensitivity margins;
3. **Runtime** — ~10 minutes, trivial;
4. **Machinery** — verified end-to-end on synthetic data at real scale; the implementation gap is small (Section 10).

The expected scientific yield: eICU would provide a genuinely out-of-sample confirmation of the bounded claims at the frozen margins — the strongest available answer to "is the MIMIC bounded null just an underpowered null?".

---

## 9. Risks, caveats, and limitations of this projection

1. **Between-fit √n scaling is the one soft assumption.** The central scenario assumes eICU's between-fit spread shrinks with √(train-n) (factor 0.385/0.415). If it does not shrink at all, the conservative scenario applies: CITL-A still certifies at ±0.05; CITL-D at ±0.10; risk ≤1 pp holds regardless. Viability is not at stake, only which margin certifies.
2. **Heavy-tail risk.** A single anomalous outer fit can inflate percentile intervals (MIMIC F2 A:RF–GB showed excess kurtosis 8–14, traced in A1.1 to repeat 4 / fold 3). `equivalence_table` already drops and counts non-finite draws; the manifest records `n_dropped`. Recommended descriptive addition to Phase D output: per-contrast excess kurtosis and 90/95 tail ratio (as Phase B's `mde.csv` does) — descriptive only, no new analysis.
3. **D-estimand precision is structurally bounded** by the 2014 internal test (11,262 / 7,833), the dominant sampling component. Already reflected in the projections.
4. **One prospective era (2015).** The cross-era IUT is trivially satisfied inside eICU; the binding constraint is the cross-feature-set IUT (F1 ∧ F2), which the worst-cell projections pass centrally.
5. **Projection methodology limits:** logit-normal approximation of prediction distributions; ρ_eff transferred from MIMIC (assumes similar prediction-correlation structure; bracketed by the optimistic/conservative scenarios); neutral calibration (a = 0, b = 1) assumed for eICU with a b-grid; MIMIC-side calibration uses actual per-architecture (a, b) (exposed data). None of these affects the qualitative verdict given the observed headroom.
6. **The smoke test's synthetic m* values are not precision estimates** (only 75 pooled draws); precision comes from Section 6.

---

## 10. Implications for the formal Phase D (implementation checklist)

1. Implement `run_phase_d(featureset, run_dir, out_dir, ...)` in `analysis/src/rigor/addendum.py` and add `--phase D` to `scripts/rigor/run_addendum_a1.py`. Needed pieces:
   - eICU variant of `_load`: set names `["internal_test", "2015"]` instead of `ERAS.tests`;
   - rebuild the task from the cache for `hospitalid`: `build_eicu_frame(cache=outputs/rigor_cache/eicu_frame.pkl)` + `build_eicu_task` (alignment verified in Section 4.6); no DB access needed at run time;
   - Layer 2 patient-clustered draws via `draw_table(..., eras=["2015"])`;
   - Layer 1 hospital-clustered draws via `layer1_draw_table` with `SetData(y, task.eras["2015"]["hospitalid"])` for the era (mirroring `sets_with_hospital_groups`);
   - `equivalence_table`/`iut_pass` with `ANCHORS` margins unchanged; risk-scale mapping via `risk_bound` on the stored era logits;
   - `manifest.json` fields: registration commit, input hashes, `eicu_read: true` **at Phase D run time**, plus a disclosure line referencing this pre-experiment document ("metadata-only pre-experiment on 2026-10-23 read no contrast values; see Bioengineering/plan/pre-experiment-phase-d-test.md").
2. Run Phase D (minutes), then Task 12 (claim compilation via `compile_claims`, blueprint updates, project memory).
3. Log the Phase D run in Section 13 of the v2 plan when executed (the A1 row's "results seen" status for eICU changes at that point).
4. Optional descriptive additions (no new analysis): per-contrast tail diagnostics (kurtosis, 90/95 ratio) in the Phase D output.

No anchors, margins, pairs, interpretation rules, or pre-registered analyses are changed by this pre-experiment.

---

## 11. Why this pre-experiment was run outside the repository

Per the author's instruction: preliminary, totally outside the formal analysis, nothing recorded in the repos, executed in `~/tmp`. This document is the durable record. Because no eICU contrast information was acquired (Section 2), the pre-experiment does not trigger a Section 13 deviation entry; the only recommended plan-facing actions are the Phase D manifest disclosure (Section 10.1) and, optionally, committing this document to time-stamp the blindness claim before Phase D runs.

---

## 12. Artifact inventory (sandbox `~/tmp/a1-phase-d-pre/`, SHA-256)

| Path | SHA-256 (first 16 hex) |
|---|---|
| `scripts/01_metadata.py` | `293ae121efeeae38` |
| `scripts/02_projection.py` | `194f2aa072bf634f` |
| `scripts/03_smoke.py` | `554357166812906b` |
| `results/metadata.json` | `88e654d4e878ee13` |
| `results/projection.csv` | `c5f6264c6ec776b0` |
| `results/projection_aux.json` | `663a21eeecc4ce4d` |
| `results/smoke.json` | `d2d60e2d494fe62a` |
| `results/hospital_table_F1.csv` | `5cbc60c3b412e610` |
| `results/hospital_table_F2.csv` | `5eba749da8e94ace` |
| `GO_NOGO_MEMO.md` (short memo) | `4f97a3dee41345b2` |
| `src/rigor/` | copy of `analysis/src/rigor` at HEAD `95bf92b` (imports only; never executed against real eICU predictions) |

`projection.csv` contains every projected cell (2 feature sets × 3 pairs × 2 estimands × 3 b-values × 3 scenarios = 324 rows) with all verdict flags.

---

## 13. What this document is not

- **Not a registered analysis.** No Section 13 row, no anchors or margins frozen or changed, no pre-registered analysis altered, no pre-registered output written.
- **Not evidence about eICU contrasts.** By design, nothing was read that could reveal any eICU calibration value or contrast. The projections in Section 6 are *ex ante* power/precision estimates conditioned on cohort metadata only.
- **Not a substitute for Phase D.** The formal run re-computes everything from the stored fits with the registered pipeline; the projections here only predict its precision.
- **Not a peek.** If any future reader needs assurance, the read/not-read log (Section 2.1), the usecols enforcement in `scripts/01_metadata.py`, and the artifact hashes (Section 12) document exactly what the pre-experiment touched.
