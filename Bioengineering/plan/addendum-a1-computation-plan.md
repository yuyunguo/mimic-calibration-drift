# Addendum A1: Bounded-Null Analyses Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the pre-registered null on RF-GB calibration slope into bounded, externally anchored claims (risk-scale bounds, certified equivalence on CITL, refit-noise and spike-in controls, and a defect-attribution factorial that explains the v1 +0.19), without altering any pre-registered analysis.

**Architecture:** New small modules under `analysis/src/rigor/` consume the stored `FitPreds` pickles and `layer1.pkl` files (no refit for Phases A and B). One generalization of `evaluate.py` lets the existing paired grouped bootstrap run on any metric. Phase C adds a 2^4 defect factorial at Layer 1 by reusing the sensitivity-spec machinery. Every phase runs behind a guard that refuses to start unless this addendum is committed.

**Tech Stack:** Python, numpy/pandas/scikit-learn/statsmodels, joblib, pytest, `uv` (existing `analysis/pyproject.toml`).

**Spec:** `Bioengineering/plan/revised-analysis-plan-v2.md` (commit 367af63, Sections 7, 9, 12, 13) and `Bioengineering/plan/editor-revision-blueprint.md`. Rationale: the pre-registered RF-GB slope null is imprecise (F1 Layer 2 95% intervals about +/-0.12 for A and +/-0.14 for D), so equivalence on slope cannot be certified at tight margins. Claims are therefore bounded per estimand with externally anchored margins. Section "Frozen anchors" below is normative.

## Global Constraints

- Nothing in `revised-analysis-plan-v2.md` Sections 1-12 is modified; only Section 13 rows are appended. Everything here is logged there as **A1, exploratory, results seen: yes (MIMIC) / no (eICU contrasts)**.
- **eICU stays unread until Phase D.** No A1 command, test, log line or manifest may open, print or summarize the existing eICU contrast files (`eICU_F*/layer*_contrasts*.csv`, `hospital_*.csv`, `loro_contrasts.csv`) before Tasks 1-10 are committed. Directory listings and CSV headers only.
- Baseline for lint and types is recorded in Task 1; "clean" means no new `ruff`/`mypy` findings relative to that baseline.
- Existing run directories (`outputs/rigor/CAL_*`, `eICU_*`, `sensitivity/S*`) are never written to. New outputs go to `outputs/rigor/addendum_a1/` and `outputs/rigor/factorial/`.
- Bootstrap stays the patient-grouped paired bootstrap (`BOOT.seed`, `BOOT.per_fit = 200`, `BOOT.layer1 = 1000`). No naive t-test on the 25 correlated folds.
- Equivalence uses the 90% interval (TOST at alpha 0.05). Across eras and across F1/F2 a claim needs every cell to pass (intersection-union). No cross-estimand correction; all A1 results are labelled exploratory.
- Repo style: files under 400 lines, `@dataclass(frozen=True)` for config, type hints and docstrings on every function, `logging` not `print`, no hardcoded hyperparameters outside `config.py`, no bare `except`.
- Run with `uv run` from `analysis/`. Verification before every commit: `uv run pytest tests/rigor -q`, `uv run ruff check .`, `uv run mypy src/rigor`.

## Frozen anchors (set before any A1 number is computed)

| Anchor | Value | Source (not the observed contrasts) |
|---|---|---|
| v1 absolute gap | 0.19 (A only) | Plan Section 2. v1 drift gaps were +0.011 and +0.008, so no D-anchor from v1 is used. |
| Risk-scale margins | **1 pp headline**; 0.5 pp and 2 pp sensitivity (probability units 0.01, 0.005, 0.02) | Decision-relevance scale at about 11% prevalence. All three reported, none chosen after the fact. |
| CITL margin | **0.05 logit headline** (about 0.5 pp: 0.05 x p(1-p) = 0.0049 at p = 0.11); 0.10 logit sensitivity (about 1 pp) | Stricter margin is the headline because CITL point estimates were seen before registration. |
| Equivalence level | 90% percentile-bootstrap interval, approximating TOST at 0.05 | Standard two one-sided tests logic. |
| Pairs | RF-GB, RF-LR, GB-LR for every A1 table | "Architecture-independent" needs all three pairs; GB-LR is exploratory (not in plan Section 7.2). |
| Placebo | All 10 seed pairs among the 5 Layer-1 algorithm seeds (`SPLITS.algo_seeds`), RF and GB | Magnitude reference, not a formal test. Layer 2 uses one fixed seed in all 25 fits, so seed variance is outside its intervals. |
| Spike-in sizes | delta = 0.00, 0.10, 0.19 | Integrity check of the pipeline and decision flags. |
| Primary scope | F1 and F2 (MIMIC); factorial F1 only | Factorial cost; F2 factorial only if the timing probe allows. |

## Review Focus

1. Non-finite or degenerate bootstrap draws (tiny era, single-class resample) are filtered and counted, never silently averaged.
2. A point estimate near zero with a wide interval must **not** pass equivalence (for example draws N(0.04, 0.01) fail at margin 0.05).
3. One failing era or feature set blocks an equivalence claim (intersection-union).
4. Re-running with the stored seeds must reproduce the stored `layer2_contrasts.csv` exactly, and no A1 script may write into a pre-registered run directory.
5. Shapley attribution with a missing cell must fail loudly; AYG cells use different cohorts, so attribution is across designs and is labelled so.

## Pre-declared interpretation rules (stated before any A1 number exists)

| Result | Wording permitted | Wording forbidden |
|---|---|---|
| CITL contrasts (A and D, all three pairs, both eras, F1 and F2) all inside +/-0.05 at the 90% level | "Intercept shift is the same across the three architectures within +/-0.05 logit (about 0.5 pp)" | Any claim beyond the three studied families |
| Some CITL cell inside +/-0.10 but not +/-0.05 | "within +/-0.10" and the failing cells named | "Identical" |
| CITL fails both margins | "bounded by m*", reported as found | "Architecture-independent" |
| Slope: 95% upper bound for RF-GB (A) below 0.19 | "a v1-sized absolute gap is excluded" | "No difference" |
| Slope risk-scale bound at or below 1 pp in all cells | "slope differences are bounded below 1 pp of predicted risk" | "Slopes are equivalent" |
| Factorial: all-four-defect cell reproduces the v1 A within its 95% interval | defect attribution via Shapley values | Causal language beyond "re-introducing these defects reproduces the artifact" |
| Factorial: it does not reproduce | report the residual as unexplained (v1 Charlson and `is_emergency` defects are not toggled) | Tuning cells until it matches |
| Placebo range smaller than an observed contrast | contrast exceeds refit noise | "Real architecture effect" (that needs Holm support) |

---

## File structure

| File | Responsibility |
|---|---|
| `src/rigor/config.py` (modify) | `AnchorSpec` frozen dataclass, `ANCHORS`, and `PLAN_PATH` (the v2 plan file) |
| `src/rigor/governance.py` (create) | `assert_addendum_registered`: refuse to run unregistered analyses |
| `src/rigor/evaluate.py` (modify) | `draw_table` generalizing `slope_draw_table` to any metric; `contrast_draws` exposing pooled A/D draws |
| `src/rigor/addendum.py` (create) | `run_phase_a/b/d`: library code behind the scripts (importable and testable) |
| `src/rigor/equivalence.py` (create) | certified bound, equivalence table, intersection-union pass |
| `src/rigor/riskscale.py` (create) | map a slope bound to a risk-scale bound |
| `src/rigor/controls.py` (create) | placebo contrasts, logit spike-in, minimum detectable effect |
| `src/rigor/claims.py` (create) | claim compiler that allows only evidence-supported wording |
| `src/rigor/splits.py`, `layer1.py`, `runner.py`, `sensitivity.py` (modify), `scripts/rigor/run_sensitivities.py` (modify) | `grouped` toggle and its pass-through |
| `src/rigor/factorial.py` (create) | cell registry, cell-to-directory map, exact Shapley attribution |
| `scripts/rigor/run_addendum_a1.py` (create) | Thin CLI over `addendum.py` (Phases A, B, D) |
| `scripts/rigor/run_factorial.py` (create) | Phase C with timing probe |
| `tests/rigor/test_{governance,equivalence,riskscale,controls,claims,factorial}.py` (create) | one file per module |

---

### Task 1: Register the addendum and add the run guard (gate G0)

**Files:**
- Modify: `analysis/src/rigor/config.py`
- Create: `analysis/src/rigor/governance.py`, `analysis/tests/rigor/test_governance.py`
- Modify: `Bioengineering/plan/revised-analysis-plan-v2.md` (Section 13 row only)

**Interfaces:**
- Produces: `ANCHORS: AnchorSpec` (frozen) with fields `v1_absolute_gap: float = 0.19`, `risk_margins: tuple[float, ...] = (0.005, 0.01, 0.02)`, `primary_risk_margin: float = 0.01`, `citl_margin: float = 0.05`, `citl_margin_sensitivity: float = 0.10`, `equivalence_level: float = 0.90`, `spike_deltas: tuple[float, ...] = (0.0, 0.10, 0.19)`, `pairs: tuple[tuple[str, str], ...] = (("RF","GB"), ("RF","LR"), ("GB","LR"))`.
- Produces: `PLAN_PATH: Path` in `config.py` (the v2 plan, `Bioengineering/plan/revised-analysis-plan-v2.md`).
- Produces: `assert_addendum_registered(plan_path: Path, tag: str = "A1") -> str` returning the commit hash of the plan file. Raises `RuntimeError` if the file is not tracked, has uncommitted changes, or has no table row (line starting with `|`) containing `f"{tag}:"`.

- [ ] **Step 0: Record the lint/type baseline:** `uv run ruff check src/rigor tests/rigor scripts/rigor` and `uv run mypy src/rigor`; write the finding counts to the ledger.
- [ ] **Step 1: Write failing tests** in `test_governance.py` using a temporary git repo: `test_anchor_defaults_are_frozen_values` (all fields above; assigning raises `dataclasses.FrozenInstanceError`), `test_unregistered_plan_raises`, `test_untracked_plan_raises`, `test_dirty_plan_raises`, `test_committed_plan_returns_hash` (40-character hash).
- [ ] **Step 2: Run** `uv run pytest tests/rigor/test_governance.py -q`. Expected: FAIL (module/attribute missing).
- [ ] **Step 3: Implement** `AnchorSpec`/`ANCHORS`/`PLAN_PATH` and `assert_addendum_registered` (use `git ls-files --error-unmatch`, `git status --porcelain -- <path>`, `git log -1 --format=%H -- <path>`, run with `cwd` the plan's directory).
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Add the Section 13 row** (author reviews text first): date, "A1: bounded-null analyses (risk-scale bounds, equivalence, controls, defect factorial)", the frozen anchors and interpretation rules above (by reference to `addendum-a1-computation-plan.md`), "Results seen: Yes for MIMIC (all slope contrasts F1/F2, Layer-1 metrics including CITL, S2-S5 F1 slope contrasts); **No for eICU contrasts**", "exploratory, does not change Section 12 outcome".
- [ ] **Step 6: Commit** with explicit paths only: `git add analysis/src/rigor analysis/tests/rigor analysis/scripts/rigor` and `git add -f Bioengineering/plan/revised-analysis-plan-v2.md Bioengineering/plan/addendum-a1-computation-plan.md` (the addendum plan is committed too, so the anchors are time-stamped). Do **not** add `analysis/pyproject.toml`, `analysis/uv.lock`, outputs, caches or `.env*`. The rigor code is currently untracked, which is why run metadata records `git_dirty_rigor`.

**Gate G0:** author approves anchors and the Section 13 wording before Task 2.

### Task 2: Generalize the paired bootstrap to any metric

**Files:**
- Modify: `analysis/src/rigor/evaluate.py` (`slope_draw_table` at line 69, `contrast_table` at line 117)
- Test: `analysis/tests/rigor/test_core.py` (add), `analysis/tests/rigor/test_equivalence.py`

**Interfaces:**
- Produces: `draw_table(fits, common, archs, stat: Callable[[np.ndarray, np.ndarray], float], n_boot: int = BOOT.per_fit, method: Optional[str] = None, eras: Sequence[str] = ERAS.tests) -> dict[tuple[str, str], np.ndarray]`. `slope_draw_table` becomes `draw_table(..., stat=calibration_slope)` with an unchanged signature.
- Produces: `contrast_draws(draws: Mapping[tuple[str, str], np.ndarray], pairs: Sequence[tuple[str, str]], eras: Sequence[str]) -> dict[tuple[str, str], np.ndarray]` keyed `(f"{est}:{a}-{b}", era)` for `est` in `A`, `D`, values 1-D pooled arrays (`A = s_era,a - s_era,b`; `D = (s_era,a - s_int,a) - (s_era,b - s_int,b)`, flattened). `contrast_table` is left unchanged (no new column, so pre-registered output schemas do not change); A1 code adds its own `metric` column.

- [ ] **Step 1: Failing tests:** `test_draw_table_slope_matches_direct_paired_draws` (2 synthetic-fit objects, `n_boot=20`: `draw_table(stat=calibration_slope)` equals a direct `paired_draws` call with the same rng seed); `test_slope_draw_table_wrapper_unchanged` (wrapper output equals `draw_table(stat=calibration_slope)`); `test_citl_draws_paired_across_archs` (two architectures with identical predictions give identical draws); `test_contrast_draws_formulas_and_shape` (A and D match hand computation; arrays 1-D of length `n_fits * n_boot`).
- [ ] **Step 2: Run.** Expected: FAIL (functions missing).
- [ ] **Step 3: Refactor** as above; keep rng seeding `BOOT.seed + 1000 * f.repeat + f.fold` so draws are identical.
- [ ] **Step 4: Run the full rigor suite.** Expected: all existing tests plus the new ones PASS.
- [ ] **Step 5: Reproduction check (manual, not in pytest; minutes of compute):** for F1, load the 25 fits and the `sets` from `layer1.pkl`, rebuild contrasts through `slope_draw_table` + `contrast_table`, and assert `np.allclose` to the stored `layer2_contrasts.csv` (estimate, ci_low, ci_high, p). Record the max absolute difference in the ledger.
- [ ] **Step 6: Commit.**

### Task 3: Certified equivalence profile

**Files:**
- Create: `analysis/src/rigor/equivalence.py`, `analysis/tests/rigor/test_equivalence.py`

**Interfaces:**
- Produces: `certified_bound(draws: np.ndarray, level: float = ANCHORS.equivalence_level) -> tuple[float, float, float, int]` returning `(lo, hi, m_star, n_dropped)` where `m_star = max(|lo|, |hi|)` and `n_dropped` counts non-finite draws.
- Produces: `equivalence_table(draws: Mapping[tuple[str, str], np.ndarray], margins: Sequence[float], scale: str, featureset: str) -> pd.DataFrame` with columns `featureset, contrast, era, scale, estimate, lo, hi, m_star, n_dropped` and one `pass_<margin>` column per margin. Keys are `(contrast, era)` as produced by `contrast_draws`. Callers concatenate feature sets and metrics (adding their own `metric` column).
- Produces: `iut_pass(table: pd.DataFrame, margin: float, by: Sequence[str]) -> pd.DataFrame`: a group (for example `["metric", "contrast"]`, spanning eras and feature sets) passes only if every row in it passes.

- [ ] **Step 1: Failing tests** (draws from `np.random.default_rng(0)`, n = 200,000): `test_wide_interval_fails_even_if_centered` (N(0, 0.2), margin 0.05 -> fail), `test_shifted_narrow_fails` (N(0.04, 0.01), margin 0.05 -> fail because the upper bound is about 0.0565), `test_tight_centered_passes` (N(0, 0.01), margin 0.05 -> pass, `m_star` within 0.001 of 0.01645), `test_nonfinite_dropped_and_counted`, `test_iut_one_failing_cell_blocks` (one failing era or feature set fails the group).
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** using `np.quantile` on the finite draws at `[(1-level)/2, 1-(1-level)/2]`.
- [ ] **Step 4: Run tests.** Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 4: Risk-scale projection

**Files:**
- Create: `analysis/src/rigor/riskscale.py`, `analysis/tests/rigor/test_riskscale.py`

**Interfaces:**
- Produces: `risk_displacement(logit: np.ndarray, delta: float) -> float` = `mean |expit(l + delta (l - mean l)) - expit(l)|`, the mean shift in predicted risk (probability units, 0.01 = 1 pp) caused by changing the slope by `delta` around the mean logit. Centering isolates the slope effect from the intercept (CITL) effect.
- Produces: `risk_bound(logits: Sequence[np.ndarray], slope_bound: float) -> float` = the maximum of `risk_displacement(l, slope_bound)` over the supplied logit vectors (conservative: use both architectures of the pair). Task 6 averages this over the 25 fits.

- [ ] **Step 1: Failing tests:** `test_zero_delta_zero_displacement`; `test_monotone_in_abs_delta` (0.05 < 0.10 < 0.20); `test_small_delta_matches_first_order` (for `delta = 0.01`, within 5% of `delta * mean(p(1-p)|l-mean l|)`); `test_wider_logit_spread_larger_displacement` (SD 0.6 vs 1.5 at the same delta).
- [ ] **Step 2: Run.** Expected: FAIL. **Step 3: Implement.** **Step 4: Run.** Expected: PASS. **Step 5: Commit.**

### Task 5: Claim compiler

**Files:**
- Create: `analysis/src/rigor/claims.py`, `analysis/tests/rigor/test_claims.py`

**Interfaces:**
- Produces: `compile_claims(eq: pd.DataFrame, contrasts: pd.DataFrame, placebo: Optional[pd.DataFrame] = None) -> pd.DataFrame` with columns `metric, contrast, estimand, verb, text`, one row per (metric, contrast) aggregated over eras and feature sets. `contrasts` is the pre-registered `contrast_table` output (the `supported` flag, 95% bounds). Allowed `verb` values, with precedence from strongest to weakest:
  - `supported_difference`: Holm-supported in any cell
  - `equivalent_within`: `iut_pass` at the stated margin (headline margins from `ANCHORS`)
  - `v1_effect_excluded`: estimand A, metric slope, 95% upper bound below `ANCHORS.v1_absolute_gap` in every cell
  - `within_refit_noise`: the **Layer-1** RF-GB estimate lies inside the range of absolute Layer-1 placebo contrasts (placebo and observed contrast are compared at the same layer only)
  - `bounded_by`: otherwise; text states `m_star`
  - the text contains "equivalent" only for `equivalent_within`.

- [ ] **Step 1: Failing tests,** one per rule, plus `test_equivalent_word_only_when_iut_passes` scanning all emitted text. **Step 2: Run.** FAIL. **Step 3: Implement.** **Step 4: Run.** PASS. **Step 5: Commit.**

### Task 6: Phase A run on stored outputs (no refit)

**Files:**
- Create: `analysis/src/rigor/addendum.py` (`run_phase_a`), `analysis/tests/rigor/test_addendum.py`, `analysis/scripts/rigor/run_addendum_a1.py` (thin CLI, `--phase A|B|D`)
- Output: `analysis/outputs/rigor/addendum_a1/{F1,F2}/` with `slope_equivalence.csv`, `slope_riskscale.csv`, `citl_contrasts.csv`, `citl_equivalence.csv`, `ici_per_fit.csv`, `manifest.json`

**Interfaces:**
- Consumes: `assert_addendum_registered`, `draw_table`, `contrast_draws`, `equivalence_table`, `iut_pass`, `risk_bound`, `ANCHORS`.
- Produces: `run_phase_a(featureset: str, run_dir: Path, out_dir: Path, plan_path: Path = PLAN_PATH) -> None`; MIMIC only (eICU is Phase D).

- [ ] **Step 1: Failing tests:** `test_phase_a_refuses_unregistered` (guard raises -> `RuntimeError` and `out_dir` not created); `test_phase_a_writes_expected_tables_on_synthetic_fits` (two small synthetic `FitPreds` and a synthetic `sets` dict in a temp `run_dir`; asserts all six files exist, `scale` values `slope` and `risk`, and `metric` values `slope` and `citl` present).
- [ ] **Step 2: Implement `run_phase_a`.** Per feature set: load `fits/*.pkl` and `sets` from `layer1.pkl` (no database or cohort rebuild); slope A/D equivalence at the 90% level for the three `ANCHORS.pairs`; map each slope bound to risk scale with `risk_bound` using both architectures' era logits, averaged over the 25 fits; CITL A/D with `stat=calibration_in_the_large` tested at the headline and sensitivity margins; per-fit `ici` differences from `layer2_fit_metrics.csv` as a descriptive cross-check (no bootstrap, because loess ICI is expected to be too slow per draw; not measured); `manifest.json` with the guard's commit hash, input file hashes and row counts. Do not read any eICU path.
- [ ] **Step 3: Run** `uv run python scripts/rigor/run_addendum_a1.py --phase A`. Expected: both feature-set directories populated; log reports `n_dropped` per contrast.
- [ ] **Step 4: Verify** that `git status` shows no changes under `outputs/rigor/CAL_*` and that `slope_equivalence.csv` estimates match `layer2_contrasts.csv`.
- [ ] **Step 5: Commit** scripts and tests (outputs stay untracked unless the author asks).

**Gate G1:** author reviews Phase A tables before any further compute.

### Task 7: Controls (Phase B, uses Layer-1 seeds, no refit)

**Files:**
- Create: `analysis/src/rigor/controls.py`, `analysis/tests/rigor/test_controls.py`
- Modify: `analysis/src/rigor/addendum.py` (`run_phase_b`)

**Interfaces:**
- Produces: `placebo_contrasts(l1: Layer1Result, arch: str, eras: Sequence[str]) -> pd.DataFrame` comparing every pair (10) of the five algorithm seeds in `seed_preds[arch]` via `layer1_draw_table` and `contrast_table`. RF and GB only; LR has one seed.
- Produces: `spike_logit(p: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray` returning `expit(c * logit(p))` with `c = b0 / (b0 + delta)` and `b0 = calibration_slope(y, p)`, which shifts the recalibration slope by exactly `delta` and leaves the intercept unchanged. Input arrays are not mutated.
- Produces: `spike_in_check(l1, arch: str, delta: float, mode: Literal["level", "drift"]) -> pd.DataFrame`. `level` scales the internal test and all eras (shifts A, not D); `drift` scales only the eras (shifts A and D). Reports estimate, 95% interval, Holm flag.
- Produces: `minimum_detectable_effect(draws: np.ndarray, power: float = 0.80, alpha: float = 0.05 / 8) -> float` = `(z_{1-alpha/2} + z_{power}) * sd(finite draws)`.

- [ ] **Step 1: Failing tests:** `test_spike_shifts_slope_by_delta` (synthetic n = 200,000 with true slope 1.0, delta 0.2 -> slope in [1.18, 1.22]); `test_spike_preserves_recalibration_intercept` (Platt intercept change below 0.02; see Amendments); `test_spike_does_not_mutate_input`; `test_mde_matches_analytic` (draws N(0, 0.1), n = 200,000 -> within 0.02 of 0.358, because `(z_{1-0.05/16} + z_{0.8}) = 2.734 + 0.842 = 3.576`); `test_placebo_pair_count` (5 seeds -> 10 rows per era and estimand); `test_placebo_zero_for_identical_seed`.
- [ ] **Step 2: Run.** FAIL. **Step 3: Implement.** **Step 4: Run.** PASS.
- [ ] **Step 5: Run phase B** (`--phase B`) for F1 and F2. Output `placebo.csv`, `spike_in.csv`, `mde.csv`. Expected, as integrity checks only: the spike-in estimate shifts by delta within 0.02 (A in both modes, D only in `drift` mode) and the interval width is essentially unchanged. Whether the shifted contrast is Holm-supported is **reported, not asserted**. The spike-in runs at Layer 1; the MDE uses the pooled Layer 2 draws.
- [ ] **Step 6: Commit.**

Notes: five seeds give ten non-independent pairs, so the placebo is a magnitude reference. It is compared with Layer-1 contrasts only. Layer 2 fits all use one seed, so seed variance sits outside the Layer 2 intervals; this is a limitation to state, and a Layer-2 reseeded placebo (25 fits) is a possible later extension not in this plan.

### Task 8: Factorial infrastructure (defect toggles)

**Files:**
- Modify: `analysis/src/rigor/splits.py` (`layer1_split`), `layer1.py` (`run_layer1`), `runner.py` (`run_task`), `sensitivity.py` (`Spec`), `analysis/scripts/rigor/run_sensitivities.py` (pass `spec.grouped_split` through)
- Create: `analysis/src/rigor/factorial.py`, `analysis/tests/rigor/test_factorial.py`

**Interfaces:**
- Produces: `layer1_split(y, groups, spec=SPLITS, grouped: bool = True)`; when `grouped=False`, use `StratifiedKFold` on rows, ignoring patient ids, with the same fold counts and seed. `run_layer1(..., grouped_split: bool = True)` skips `assert_group_disjoint` when false. `Spec.grouped_split: bool = True`.
- Produces: `FACTORS = ("tuning", "leak", "era", "split")`; `cell_spec(cell: frozenset[str]) -> Spec` mapping `tuning` to `grids=_v1_grids`, `leak` to `extra_cols=("n_diagnoses_all",)`, `era` to `design="AYG"`, `split` to `grouped_split=False`; `cell_id(cell) -> str` (for example `FX_tuning+era`, empty set -> `FX_none`); `cell_dir(cell: frozenset[str], root: Path = OUTPUT_ROOT) -> Path` mapping the four existing cells to their directories (none -> `CAL_F1_hospital_expire_flag`, `{leak}` -> `sensitivity/S2_CAL_F1_hospital_expire_flag`, `{tuning}` -> `sensitivity/S4_CAL_F1_hospital_expire_flag`, `{era}` -> `sensitivity/S5_AYG_F1_hospital_expire_flag`) and every other cell to `factorial/<cell_id>`.
- Existing cells reused without rerun (all four `layer1.pkl` files verified present). Twelve cells are new.
- The `split` factor is the **patient-ungrouped Layer-1 split** only. It does not reproduce v1's exact 80/20 stratified design (no validation set), and the label in the manuscript must say so.

- [ ] **Step 1: Failing tests:** `test_ungrouped_split_shares_patients` (synthetic ids with repeats: `assert_group_disjoint` raises when `grouped=False`, passes when `True`); `test_grouped_default_unchanged` (identical indices to the pre-change function, checked against indices frozen from the current code before editing); `test_cell_spec_maps_factors`; `test_sixteen_unique_cell_ids`; `test_cell_dir_maps_existing_cells` (four existing directories each contain `layer1.pkl`, skipped if outputs absent).
- [ ] **Step 2: Run.** FAIL. **Step 3: Implement.** **Step 4: Run full suite.** PASS (existing sensitivity tests unchanged). **Step 5: Commit.**

Scope limit to state in the manuscript: the v1 Charlson mapping and `is_emergency` defects are not toggled (v1 feature code is not reimplemented), so any reproduction gap is reported, not tuned away.

### Task 9: Timing probe, then the twelve new cells (gate G2)

**Files:**
- Create: `analysis/scripts/rigor/run_factorial.py`
- Output: `analysis/outputs/rigor/factorial/FX_*/` (Layer 1 only)

- [ ] **Step 1: Implement** `run_factorial.py --probe` (runs `FX_split` for F1 with `layer1_only=True` and logs wall time) and `--cells missing` (runs every cell without a `layer1.pkl`, F1 only, `layer1_only=True`, `n_jobs` from the CLI).
- [ ] **Step 2: Run the probe;** report wall time and extrapolate to twelve cells.

**Gate G2:** author approves the full run based on the measured time, and states where it runs (this machine or the workstation the author has offered; the workstation's access path and a copy of `outputs/rigor_cache/` and the code branch must be confirmed first). Do not launch the remaining cells before this approval. If the timing allows, ask whether to add the F2 factorial.

- [ ] **Step 3: Run** `--cells missing` in the background. Expected: twelve `layer1.pkl` files, resumable.
- [ ] **Step 4: Verify** all sixteen cells have `layer1.pkl` before Task 10.

### Task 10: Shapley attribution of the v1 gap

**Files:**
- Modify: `analysis/src/rigor/factorial.py`, `analysis/tests/rigor/test_factorial.py`
- Modify: `analysis/scripts/rigor/run_factorial.py` (`--summarize`)

**Interfaces:**
- Produces: `shapley(values: Mapping[frozenset[str], float]) -> dict[str, float]`; raises `KeyError` if any of the sixteen cells is missing.
- Produces: `cell_value(l1: Layer1Result, era: str, estimand: Literal["A", "D"]) -> float` (RF-GB point estimate from `layer1_draw_table` and `contrast_table`).

- [ ] **Step 1: Failing tests:** `test_shapley_efficiency` (sum of attributions equals `v(all) - v(none)`); `test_shapley_additive_game` (additive values return each factor's own effect); `test_shapley_pure_interaction_split_equally`; `test_missing_cell_raises`.
- [ ] **Step 2: Run.** FAIL. **Step 3: Implement exact enumeration over 4! orderings.** **Step 4: Run.** PASS.
- [ ] **Step 5: Run `--summarize`.** Outputs `factorial_cells.csv` (sixteen rows: A and D for 2017-19 and 2020-22 with 95% intervals), `shapley.csv` (A and D, both eras), `shapley_stability.csv` (whether the ranking of the four factors agrees across A/D and the two eras, with the Spearman rank correlation), and `v1_reproduction.csv` comparing `v(all four defects)` with the v1 values +0.191 (2017-19) and +0.187 (2020-22). Report the comparison as found.
- [ ] **Step 6: Commit.**

Note: AYG cells use different cohorts, so attribution is across designs. Cell intervals are descriptive and independent-bootstrap-based; no interval is placed on the Shapley values.

### Task 11: eICU confirmation of the fixed-margin claims (Phase D)

**Files:**
- Modify: `analysis/scripts/rigor/run_addendum_a1.py` (phase D)
- Output: `outputs/rigor/addendum_a1/eICU_F{1,2}/`

- [ ] **Step 1: Inspect the layout only** of `outputs/rigor/eICU_F1/` (file names, CSV column headers, `fits/` count and the pickle's attribute names, never data rows) and confirm which grouping the stored sets use. Write down the finding in the manifest before coding. Phase D is the first point at which eICU contrast values may be displayed, and only after Tasks 1-10 are committed.
- [ ] **Step 2: Apply** the Task 6 pipeline with margins from `ANCHORS` unchanged. Layer 2 patient-clustered draws via `draw_table`; Layer 1 hospital-clustered draws via `layer1_draw_table` with hospital ids as groups.
- [ ] **Step 3: Run phase D.** Expected: tables written; the manifest states whether eICU results had been viewed before A1 was registered.
- [ ] **Step 4: Commit.**

### Task 12: Assemble, bind, and record

**Files:**
- Create: `Bioengineering/plan/addendum-a1-results.md` (generated tables and claims)
- Modify: `Bioengineering/plan/editor-revision-blueprint.md`, memory file `project-bioengineering-submission.md`

- [ ] **Step 1: Run `compile_claims`** on Phases A, B, D outputs; write `claims_table.md` with one row per claim and the file and row each number comes from (the claim ledger of blueprint Section 2, item 6).
- [ ] **Step 2: Update the blueprint** statuses (items 3 and 4 of the editor mapping, borrowed practices 5 and 6) and record which claims survived.
- [ ] **Step 3: Update project memory** with the A1 commit hash, what ran, and what the factorial found.
- [ ] **Step 4: Final verification:** `uv run pytest tests/rigor -q`, `uv run ruff check src/rigor tests/rigor scripts/rigor`, `uv run mypy src/rigor` (no new findings versus the Task 1 baseline), and `git status` confirming no pre-registered output directory changed.

---

## Self-review

- **Spec coverage:** risk-scale projection (T4, T6), certified profile (T3, T6), placebo and spike-in (T7), defect factorial and v1 reproduction (T8-T10), CITL equivalence with external margin (T6) and eICU confirmation (T11), claim compiler (T5, T12), registration discipline (T1). The per-fit ICI cross-check is descriptive because loess ICI is too slow per bootstrap draw.
- **Not covered, by design:** a Layer-2 reseeded placebo, reimplementing v1 feature bugs, the F2 factorial (decided at G2), and any manuscript rewrite (waits for co-author review).
- **Proofread 2026-10-23, corrections applied:** MDE example value (0.334 -> 0.358); placebo pair count made consistent (10 pairs); `contrast_draws` added because `contrast_table` does not expose draws; `metric` column removed from `contrast_table` to keep pre-registered schemas; phase logic moved into an importable `addendum.py`; claims precedence and Layer-1-only placebo comparison defined; headline margins designated; GB-LR pair added; pre-declared interpretation rules added; eICU blindness made an explicit constraint; commit paths made explicit (unrelated `pyproject.toml`/`uv.lock` changes excluded); lint baseline step added; `cell_dir` mapping added; spike-in outcome no longer asserted.
- **Type consistency:** `draw_table` keys `(set, arch)` are consumed unchanged by `contrast_table`; `equivalence_table` keys `(contrast, era)` match `contrast_table` output columns.
- **Proportion:** signatures, test names and values only; bodies left to the implementer.

## Amendments (after registration at commit 0784ca4; the registered text is in git history)

- **2026-10-23, Task 7.** The registered plan said the spike-in "leaves the intercept unchanged" and tested `spike_preserves_citl`. Rescaling logits by `c` about zero preserves the **recalibration (Platt) intercept** `a` (logit P = a + (b/c) z') but changes **offset-CITL** by about `(1 - c) * mean(logit)`. The test now checks the Platt intercept, and the spike-in is applied to slope contrasts only. No anchor, margin or interpretation rule changed.
- **2026-10-23, Task 5.** `compile_claims` takes a fourth optional argument `layer1` (Layer-1 RF-GB estimates) and returns a `holds` column listing every verb that holds. No rule changed.
- **2026-10-23, Phase B outputs.** `mde.csv` also reports the 90%/95% interval-width ratio and excess kurtosis of the Layer-2 slope draws, to check the heavy tails seen in F2 in Phase A. Descriptive only.
