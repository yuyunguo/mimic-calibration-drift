# Outlier and Influential-Observation Protocol (Addendum A1.2)

**Status: DRAFT for author review. Not registered.** Becomes binding only when its Section 13 row is approved and committed together with this file.
**Date:** 2026-10-23. **Classification:** exploratory, post hoc. Sections 1–12 of `revised-analysis-plan-v2.md`, Addendum A1 and Addendum A1.1 are unchanged. The pre-registered primary results stay in the paper exactly as computed.

## 1. Principles

1. An observation is influential only relative to a stated estimand. State the estimand first.
2. Outliers are handled by modeling and robust estimation, not by deletion. Exclusion of data is limited to confirmed errors under a rule written before looking at outcome associations.
3. Cause decides treatment. Classify before acting: **E** error or impossible value; **R** real and rare; **P** procedure instability; **S** structural (subgroup or site).
4. Detection is outcome-blind and leakage-free: any data-driven cut-off at patient level is fitted on training rows only, and flags use robust statistics (median/MAD), never normality-based tests.
5. Influence is quantified in addition to the primary analysis, never instead of it.
6. A claim is worded at the strength of its **least favorable** estimator in a pre-declared sensitivity set. If a claim holds only after removing a point, it is not claimed.
7. Each level is applied uniformly to all of its cells (the fit-level rules to all 72 contrast cells in both databases and both feature sets), and the denominator is reported.
8. Real shifts are signal, not outliers (for example the 2020–22 intercept rise).

## 2. Estimands for the architecture contrasts

- **T1, single-run contrast.** The contrast one analyst would see from one execution of the whole pipeline (tuning included). This is the pre-registered pooled-draw interval (plan Section 7.3). It includes between-fit variation as part of its spread. Unchanged and retained as primary.
- **T2, expected contrast over training splits.** The mean of the per-fit contrast over the 25 outer fits, with uncertainty from both fit sampling and test-set sampling.

The difference between T1 and T2 is itself reported: it measures how unstable a single run is.

## 3. Rules by level

### L1. Value level (vitals, laboratory values)
- **Mapping to the cause classes:** a value outside the a-priori bounds cannot be told apart as error (E) or real-and-rare (R) from the data alone, so no value is deleted or classified one by one. It is clipped in the primary pipeline and handled three other ways in S13.
- **Primary pipeline unchanged:** a-priori clip bounds in `FeatureSpec.clip_ranges` (heart rate 20–300, systolic BP 40–280, respiratory rate 4–60, SpO2 50–100, creatinine 0.1–20, WBC 0.1–100), training-only median imputation, missingness indicators.
- **Plausibility audit (new, descriptive):** for each vital sign and laboratory value, era and database (F1 uses no clipped variables, so for F1 the audit reports only range summaries of age and the two prior-history counts): n missing, n below lower bound, n above upper bound, proportion clipped. Flag a variable if its clipped proportion differs by more than 2-fold between any two eras and at least 20 values are clipped in the larger one (descriptive thresholds, fixed now; the count floor prevents trivial ratios of tiny proportions). The audit needs pre-clipping values; confirm the cached cohort frames hold them, and rebuild from source if not. Purpose: show that cleaning does not differ by era in a way that could create a drift artifact.
- **Sensitivity S13 (MIMIC, Layer 1, F2 only, because F1 has no clipped variables; extended to F1+ only if S7 is run).** Three alternatives to the primary handling:
  - S13a: no clipping. Logistic regression extrapolates linearly in the spline tails, so S13a may degrade it; it is reported as found.
  - S13b: clip at the 0.5th and 99.5th percentiles of the Layer-1 **training partition** (fitted on those rows only, applied unchanged to validation, test and all eras).
  - S13c: values outside the a-priori bounds set to missing, with a missingness indicator, instead of clipped. The indicator then covers both originally missing and implausible values; this is stated in the report.
- **Readout:** RF-GB, RF-LR and GB-LR A and D slope contrasts and CITL contrasts. A conclusion is "changed" if any status flips: v1-gap exclusion, a CITL margin pass, or the sign of an estimate with its interval excluding zero.

### L2. Outcome label
No exclusion. S10 (30-day mortality; pre-registered in plan Section 9 but not yet run) is the sensitivity analysis for discharge-disposition misclassification; this protocol relies on it being run or its omission being logged.

### L3. Patient influence on the calibration slope
- Report ICI, E50 and E90 beside the slope (already in plan Section 7.1).
- **slope98:** the calibration slope computed on a **common subset**: patients whose mean predicted logit across the three architectures lies between the 1st and 99th percentile of that set. Using one subset for all architectures keeps the contrasts paired.
- **Leverage share:** the fraction of the slope's information, sum of v_i (l_i - lbar_v)^2 with v_i = p_i(1-p_i) and lbar_v = sum(v_i l_i) / sum(v_i), carried by the 1% of observations with the largest |l_i - lbar_v|.
- Readout: Layer 1, MIMIC and eICU, F1 and F2, internal test and every era, reported beside the slope. Descriptive, no new test. slope98 cuts at percentiles of the evaluation set's predictions; this is an evaluation-only sensitivity, no model is refit, so it is exempt from the training-rows-only rule of principle 4.

### L4. Site level (eICU hospitals)
- Source: the stored per-hospital slopes and RF-GB differences with their variances (`hospital_slopes.csv`: 94 hospitals with enough events in F1; the count is reported per feature set and is not the 208 hospitals of the cohort).
- Leave-one-hospital-out of the pooled estimate (REML with Hartung-Knapp-Sidik-Jonkman interval), plus tau^2, I^2 and the prediction interval.
- Flag a hospital if its studentized deleted residual for the RF-GB difference exceeds 3 in absolute value, where the residual is (d_i - mu_(-i)) / sqrt(v_i + tau2_(-i) + se2_(-i)), computed with hospital i left out of mu, tau2 and se2. Flag only; no removal. About 0.25 false flags are expected per feature set at k = 94.

### L5. Fit level (the procedure)
- **Unit and per-fit values.** The unit is the outer fit (25 fits, 5 repeats x 5 folds). For each fit j, the contrast value c_j is the point estimate on the full era set from stored predictions (A and D, each pair, each era, both metrics: slope and CITL).
- **Flag.** Modified z = 0.6745 (c_j - median) / MAD, with MAD = median |c_j - median|. Flag if its absolute value exceeds **3.5** (a constant, not tuned). If MAD = 0, flag none and record it.
- **Determinism check for each flagged fit.** Re-run that fit's tuning and prediction with identical inputs and seeds; the recomputed predictions must match the stored ones (maximum absolute difference below 1e-9). A mismatch is investigated before anything else. **If a defect is found (leakage-guard failure, non-determinism, data error), the code is corrected and every affected analysis is rerun in full; the fit is never dropped.**
- **Cause label for each flagged fit** (principle 3): **E** if the determinism check fails; **P** if the check passes and the fit's selected configuration differs from the modal one in the other 24 fits; otherwise "unexplained". If the selected configurations are bimodal, the flagged fits reflect configuration choice, and the finding is reported as configuration instability, not as outliers.
- **Mechanism trace for each flagged fit.** From `layer2_selected.csv`: selected hyperparameters, inner cross-validated log-loss, and how often each selected configuration appears in the other 24 fits. Per-candidate inner scores are not stored for Layer 2; recovering them would require re-running that fit's inner cross-validation, an exploratory follow-up outside this protocol.
- **Estimators (all computed for every cell):**
  - **T1 primary:** the pre-registered pooled interval, outlier included.
  - **T2a:** the draws are recomputed with `draw_table` from the stored predictions (its seed rule reproduces the stored contrasts, verified in A1 Task 2); the 200 draws per fit are not otherwise persisted. For fit j, c_j is its point contrast, m_j the mean of its 200 draws, and e_{j,b} = draw_{j,b} - m_j (centered on its own mean, so bootstrap bias does not shift the estimate). Each of B = 10,000 replicates is: the mean of c_j over 25 fits resampled with replacement, **plus one** e_{i,b} chosen at random from a randomly chosen fit i. Seed 20261023 + cell index, cells enumerated in the order (database, feature set, metric, pair [RF-GB, RF-LR, GB-LR], estimand [A, D], era). Percentile intervals at 95% (exclusion claims) and 90% (equivalence).
    - The single added term represents test-set sampling error. For estimand A all fits are evaluated on the same era patients, so this error is shared and **not** averaged down by the number of fits; one added term (perfect correlation) is conservative. The internal test set is also the same set for every fit, so for estimand D its sampling error is shared in the same way and one added term is the right model; D is validated like A (below).
  - **T2a validation (estimands A and D, MIMIC F2 slope, RF-GB, both prospective eras; B = 500):** recompute the mean with patient resamples genuinely shared across fits, on top of the fit resampling, and confirm the T2a interval is not narrower by more than 10% of its width (a tolerance fixed now, because B = 500 percentile endpoints are noisy). If it is, the shared-resample version replaces T2a for all cells of that estimand and the cost is accepted.
  - **T2b (sensitivity):** the same construction with the 5 repeats as the resampled blocks. Expected to be wide and granular; it reflects the overlap of training sets between folds.
  - **Robust location:** the median and the 20% trimmed mean of the 25 per-fit values, with the same two-stage bootstrap. Reported alongside, not part of the conclusion rule; a large gap between mean and median is reported as a heavy-tail indicator.
  - **Influence:** leave-one-fit-out recomputation of the T1 bounds and the T2a mean and bounds, at both 95% and 90%, so that exclusion and equivalence claims are each checked at their own level. Report the minimum, maximum and the most influential fit.
  - **Variance decomposition:** between-fit variance (variance of the m_j) and within-fit variance (mean over fits of the variance of the stored draws), and the intraclass correlation between / (between + within). Approximate T2 variance: between/25 + within.
- **Candidate reference (not used, to verify before citing):** Nadeau and Bengio's corrected variance for repeated resampling.
- **k** in the wording below means the number of the 25 fits whose own contrast value c_j lies beyond the claim bound (for example c_j >= 0.19 for the v1-sized gap, or |c_j| > the margin for an equivalence claim).

## 4. Conclusion rule

A claim is worded by the least favorable of T1, T2a, T2b and the leave-one-fit-out worst case. The column "T2a and T2b" passes only if both pass. The intersection-union across eras and feature sets of the equivalence claims is applied within each estimator before the estimators are combined. "Leave-one-out worst" is the result of whichever of the 25 leave-one-fit-out analyses makes the claim hardest to hold; the most favorable leave-one-out result is never used to support a claim.

| T1 | T2a and T2b | Leave-one-out worst | Permitted wording |
|---|---|---|---|
| passes | passes | passes | "robustly" (the claim as stated) |
| fails | passes | passes | "in expectation over training splits; a single run can exceed it (k of 25 fits did)" |
| passes | fails | any | the T2 failure is reported as the binding result (T2 is narrower than T1 by construction, so this row should not occur; if it does, check for a computation error first) |
| fails | fails | any | bounded-by wording only, with the largest bound |
| any | any | fails | the claim depends on a single fit and is not made |

Applies to: "a v1-sized gap (0.19) is excluded" (95% upper bounds); "equivalent within margin" (90% intervals); "bounded by m*" (largest bound across estimators).

**Leave-one-out column.** The column is evaluated within each estimator that passes in its own column (T1 where T1 passes; T2a where it passes; leave-one-out is computed for T1 and T2a only, as in L5). It passes if every such estimator still passes after the removal of any single fit, using the same interval level as the claim (95% upper bounds for exclusion claims, 90% intervals for equivalence claims). An estimator that already fails in its own column is not evaluated again here, so a T1 failure is not counted a second time as dependence on a single fit; if no estimator passes, the column is not evaluated. The fifth row therefore applies only when a passing estimator stops passing once one fit is removed. *Clarification recorded after the MIMIC F2 results were seen (Section 13, 2026-10-24); it follows from the structure of the table, where the second row could not otherwise occur, and the supplement reports the result under the alternative reading in which the column is evaluated under T1.*

## 5. Reporting contract

- Main text: one sentence on the rule and the counts, for example "No data points or fits were excluded; k of N fit-level contrasts were flagged by a prespecified robust criterion and are reported under both estimands."
- Supplement: per-fit contrast table with flags (source data); plausibility audit table; S13 sensitivity matrix; slope98 and leverage-share table; hospital leave-one-out table; variance decomposition.
- The rule, its post hoc status, the number flagged over the number of cells, the number excluded (0), and the robustness result are all stated. Reporting follows the TRIPOD+AI items on data handling (item numbers to be verified against the published checklist before citing).

## 6. Scope and expected size of work

- **Cells:** MIMIC 2 eras x 3 pairs x 2 estimands = 12 per feature set, and eICU 1 era x 3 x 2 = 6 per feature set, for slope and for CITL: 72 cells in total. Under normality P(|z| > 3.5) = 0.000465, so about 0.84 (cell, fit) pairs are expected to be flagged by chance (72 x 25 x 0.000465). Cells share the same 25 fits, so one bad fit flags many cells; the count that matters is the number of **distinct fits** flagged per database and feature set, reported separately from the cell count. The MAD-scaled score is somewhat heavier-tailed at n = 25; more than about 3 flagged pairs outside a single recurring fit would indicate heavy tails (descriptive guide, not a test).
- **Compute:** L5, L3 and L4 use stored predictions and per-hospital files only (minutes). The T2a shared-resample validation (B = 500, one cell group) is the heaviest of these, on the order of tens of minutes. The determinism check re-runs one nested fit per flagged fit. The plausibility audit uses the cached cohort frames. S13 is Layer 1, F2 only: three variants at roughly 2 to 3 minutes each, judged from the F2 factorial timings of 111 to 184 seconds for the slow cells.
- **Code:** `src/rigor/influence.py` (L5), `src/rigor/plausibility.py` (L1, S13 variants), slope98 and leverage share in `src/rigor/influence.py` or a separate small module, tests under `tests/rigor/`, outputs in `outputs/rigor/addendum_a1/outlier/`. Built under the same TDD rules, behind the registration guard.

## 7. Limits stated in advance

- Post hoc: the outlier fit (repeat 4, fold 3, RF `max_features=sqrt`) and the F2 per-fit spread were seen before this protocol was written.
- The 25 fits are not independent (overlapping training sets); T2b is the conservative bound.
- This protocol cannot narrow the pre-registered T1 interval. If T1 does not exclude 0.19 in MIMIC F2, the paper says so.
- S13 is MIMIC F2 only. An eICU extension needs a Section 13 amendment.
- T2a assumes perfectly correlated test-set sampling error across fits (conservative); the validation step checks that this does not understate uncertainty.
