"""Addendum A1 phase runners: bounded-null analyses on stored fits (no refitting).

Phase A reads the 25 stored Layer-2 fits and ``layer1.pkl`` of a pre-registered MIMIC run and
writes new tables under a separate output directory. Phase D applies the same pipeline with
frozen margins to the stored eICU fits (Task 11). Every run first checks that the addendum is
registered in a committed Section 13 row.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence, cast

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

from .bootstrap import percentile_ci, two_sided_p
from .cohort_eicu import build_eicu_frame, build_eicu_task
from .config import ANCHORS, BOOT, ERAS, PLAN_PATH
from .controls import minimum_detectable_effect, placebo_contrasts, spike_in_check
from .equivalence import equivalence_table, iut_pass, pass_col
from .evaluate import contrast_draws, draw_table, layer1_draw_table
from .governance import assert_addendum_registered, code_provenance
from .layer1 import Layer1Result, SetData
from .layer2 import FitPreds
from .metrics import calibration_in_the_large, calibration_slope, to_logit
from .riskscale import risk_bound

logger = logging.getLogger(__name__)

ARCHS = ("RF", "LR", "GB")
EICU_TEST_ERA = "2015"  # temporal test era label created by cohort_eicu.build_eicu_task


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _load(
    run_dir: Path, names: Sequence[str] = ("internal_test", *ERAS.tests)
) -> tuple[list[FitPreds], dict[str, SetData]]:
    with open(run_dir / "layer1.pkl", "rb") as fh:
        l1 = pickle.load(fh)
    fit_paths = sorted((run_dir / "fits").glob("fit_r*_k*.pkl"))
    fits = []
    for p in fit_paths:
        with open(p, "rb") as fh:
            fits.append(pickle.load(fh))
    fits.sort(key=lambda f: (f.repeat, f.fold))
    return fits, {n: l1.sets[n] for n in names}


def _load_l1(run_dir: Path) -> object:
    with open(run_dir / "layer1.pkl", "rb") as fh:
        return pickle.load(fh)


def _descriptive(featureset: str, metric: str, cd: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    rows = []
    for (contrast, era), d in cd.items():
        lo, hi = percentile_ci(d, BOOT.alpha)
        rows.append({"featureset": featureset, "metric": metric, "contrast": contrast, "era": era,
                     "estimate": float(np.nanmean(d)), "ci_low": lo, "ci_high": hi,
                     "p_unadjusted": two_sided_p(d)})
    return pd.DataFrame(rows)


def _risk_table(featureset: str, slope_eq: pd.DataFrame, fits: Sequence[FitPreds]) -> pd.DataFrame:
    """Map each slope bound to the mean displacement of predicted risk (probability units)."""
    rows = []
    for _, r in slope_eq.iterrows():
        a, b = str(r["contrast"]).split(":")[1].split("-")
        bound, est = [], []
        for f in fits:
            logits = [to_logit(f.preds[a][r["era"]]), to_logit(f.preds[b][r["era"]])]
            bound.append(risk_bound(logits, float(r["m_star"])))
            est.append(risk_bound(logits, float(r["estimate"])))
        m_star = float(np.mean(bound))
        row: dict[str, object] = {
            "featureset": featureset, "metric": "slope", "scale": "risk",
            "contrast": r["contrast"], "era": r["era"], "estimate": float(np.mean(est)),
            "m_star": m_star, "n_dropped": int(r["n_dropped"]),
        }
        for m in ANCHORS.risk_margins:
            row[pass_col(m)] = bool(m_star <= m)
        rows.append(row)
    return pd.DataFrame(rows)


def _ici_table(featureset: str, run_dir: Path,
               eras: Sequence[str] = ERAS.prospective) -> pd.DataFrame:
    """Per-fit ICI differences between architectures (descriptive; no bootstrap)."""
    m = pd.read_csv(run_dir / "layer2_fit_metrics.csv")
    m = m[m["set"].isin(eras)]
    wide = m.pivot_table(index=["repeat", "fold", "set"], columns="arch", values="ici").reset_index()
    frames = [pd.DataFrame({"featureset": featureset, "pair": f"{a}-{b}", "era": wide["set"],
                            "repeat": wide["repeat"], "fold": wide["fold"],
                            "ici_diff": wide[a] - wide[b]}) for a, b in ANCHORS.pairs]
    return pd.concat(frames, ignore_index=True)


def run_phase_a(
    featureset: str, run_dir: Path, out_dir: Path, plan_path: Path = PLAN_PATH,
    n_boot: int = BOOT.per_fit,
) -> None:
    """Slope and CITL certified-equivalence profiles for one MIMIC feature set."""
    commit = assert_addendum_registered(plan_path)
    fits, common = _load(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, eras = ANCHORS.pairs, ERAS.prospective

    slope_draws = draw_table(fits, common, ARCHS, calibration_slope, n_boot, eras=ERAS.tests)
    slope_cd = contrast_draws(slope_draws, pairs, eras)
    slope_eq = equivalence_table(slope_cd, (), "slope", featureset)
    slope_eq.insert(1, "metric", "slope")
    slope_eq.to_csv(out_dir / "slope_equivalence.csv", index=False)
    _risk_table(featureset, slope_eq, fits).to_csv(out_dir / "slope_riskscale.csv", index=False)

    citl_draws = draw_table(fits, common, ARCHS, calibration_in_the_large, n_boot, eras=ERAS.tests)
    citl_cd = contrast_draws(citl_draws, pairs, eras)
    citl_eq = equivalence_table(citl_cd, (ANCHORS.citl_margin, ANCHORS.citl_margin_sensitivity),
                                "logit", featureset)
    citl_eq.insert(1, "metric", "citl")
    citl_eq.to_csv(out_dir / "citl_equivalence.csv", index=False)
    _descriptive(featureset, "citl", citl_cd).to_csv(out_dir / "citl_contrasts.csv", index=False)
    _ici_table(featureset, run_dir).to_csv(out_dir / "ici_per_fit.csv", index=False)

    inputs = {"layer1.pkl": _sha(run_dir / "layer1.pkl"),
              **{p.name: _sha(p) for p in sorted((run_dir / "fits").glob("fit_r*_k*.pkl"))}}
    (out_dir / "manifest.json").write_text(json.dumps({
        "phase": "A", "featureset": featureset, "registration_commit": commit, **code_provenance(),
        "created": datetime.now(timezone.utc).isoformat(), "n_fits": len(fits), "n_boot": n_boot,
        "n_dropped_total": int(slope_eq["n_dropped"].sum() + citl_eq["n_dropped"].sum()),
        "eicu_read": False, "inputs": inputs}, indent=2))
    logger.info("phase A %s written to %s", featureset, out_dir)


def _summarize(root: Path, featuresets: Sequence[str], out_name: str) -> pd.DataFrame:
    """Intersection-union pass over eras and feature sets; writes ``out_name`` under ``root``."""
    risk = pd.concat([pd.read_csv(root / fs / "slope_riskscale.csv") for fs in featuresets])
    citl = pd.concat([pd.read_csv(root / fs / "citl_equivalence.csv") for fs in featuresets])
    parts = []
    for table, scale, margins in ((risk, "risk", ANCHORS.risk_margins),
                                  (citl, "logit", (ANCHORS.citl_margin, ANCHORS.citl_margin_sensitivity))):
        for m in margins:
            t = iut_pass(table, m, ["metric", "contrast"])
            worst = table.groupby(["metric", "contrast"], sort=False)["m_star"].max()
            t["worst_m_star"] = t.set_index(["metric", "contrast"]).index.map(worst)
            parts.append(t.assign(scale=scale, margin=m))
    summary = pd.concat(parts, ignore_index=True)
    summary.to_csv(root / out_name, index=False)
    return summary


def summarize_phase_a(root: Path, featuresets: Sequence[str]) -> pd.DataFrame:
    """Intersection-union summary of the MIMIC Phase A outputs; writes ``iut_summary.csv``."""
    return _summarize(root, featuresets, "iut_summary.csv")


def summarize_phase_d(root: Path, featuresets: Sequence[str]) -> pd.DataFrame:
    """Intersection-union summary of the eICU Phase D outputs; writes ``iut_summary_eicu.csv``."""
    return _summarize(root, featuresets, "iut_summary_eicu.csv")


def run_phase_b(
    featureset: str, run_dir: Path, out_dir: Path, plan_path: Path = PLAN_PATH,
    n_boot_l1: int = BOOT.layer1, n_boot_l2: int = BOOT.per_fit,
) -> None:
    """Placebo, spike-in integrity check and minimum detectable effect (no refitting)."""
    commit = assert_addendum_registered(plan_path)
    l1 = _load_l1(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    placebo = pd.concat([placebo_contrasts(l1, a, ERAS.prospective, n_boot_l1)  # type: ignore[arg-type]
                         for a in ("RF", "GB")], ignore_index=True)
    placebo.insert(0, "featureset", featureset)
    placebo.to_csv(out_dir / "placebo.csv", index=False)

    spikes = pd.concat([spike_in_check(l1, "RF", d, m, n_boot_l1)  # type: ignore[arg-type]
                        for m in ("level", "drift") for d in ANCHORS.spike_deltas],
                       ignore_index=True)
    base = spikes[spikes["delta"] == 0.0].groupby(["contrast", "era"])["estimate"].first()
    spikes["shift_vs_delta0"] = spikes["estimate"].to_numpy() - spikes.set_index(
        ["contrast", "era"]).index.map(base).to_numpy()
    spikes.insert(0, "featureset", featureset)
    spikes.to_csv(out_dir / "spike_in.csv", index=False)

    fits, common = _load(run_dir)
    draws = draw_table(fits, common, ARCHS, calibration_slope, n_boot_l2, eras=ERAS.tests)
    rows = []
    for (contrast, era), d in contrast_draws(draws, ANCHORS.pairs, ERAS.prospective).items():
        q = np.quantile(d[np.isfinite(d)], [0.025, 0.05, 0.95, 0.975])
        mde = minimum_detectable_effect(d)
        rows.append({"featureset": featureset, "contrast": contrast, "era": era,
                     "sd": float(np.std(d, ddof=1)), "mde_80": mde,
                     "mde_below_v1_gap": bool(mde < ANCHORS.v1_absolute_gap),
                     "tail_ratio_90_95": float((q[2] - q[1]) / (q[3] - q[0])),
                     "excess_kurtosis": float(kurtosis(d[np.isfinite(d)]))})
    pd.DataFrame(rows).to_csv(out_dir / "mde.csv", index=False)
    (out_dir / "manifest_B.json").write_text(json.dumps({
        "phase": "B", "featureset": featureset, "registration_commit": commit, **code_provenance(),
        "created": datetime.now(timezone.utc).isoformat(), "n_fits": len(fits),
        "n_boot_layer1": n_boot_l1, "n_boot_layer2": n_boot_l2, "eicu_read": False,
        "inputs": {"layer1.pkl": _sha(run_dir / "layer1.pkl")}}, indent=2))
    logger.info("phase B %s written to %s", featureset, out_dir)


def _assert_eicu_era_alignment(era: str, era_df: pd.DataFrame, l1: Layer1Result) -> None:
    """Fail loudly unless the rebuilt eICU era rows match the stored set (Task 11 alignment)."""
    if "hospitalid" not in era_df.columns:
        raise RuntimeError(f"eICU cohort frame lacks hospitalid for era {era}")
    if not np.array_equal(era_df["subject_id"].to_numpy().astype(str),
                          np.asarray(l1.sets[era].groups).astype(str)):
        raise RuntimeError(f"eICU frame subject ids do not align with stored {era} groups")
    if not np.array_equal(era_df["died"].to_numpy().astype(int),
                          np.asarray(l1.sets[era].y).astype(int)):
        raise RuntimeError(f"eICU frame outcomes do not align with stored {era} outcomes")


def run_phase_d(
    featureset: str, run_dir: Path, out_dir: Path, plan_path: Path = PLAN_PATH,
    n_boot: int = BOOT.per_fit, n_boot_l1: int = BOOT.layer1,
    frame: Optional[pd.DataFrame] = None,
) -> None:
    """Phase D (Task 11): the Phase A pipeline with frozen ANCHORS margins on the stored
    eICU fits.

    Layer 2 uses patient-clustered paired draws. Layer 1 adds a hospital-clustered slope
    view (``layer1_draw_table`` with eICU hospital ids as the era groups, attached from the
    cached cohort frame after asserting row alignment). Loading the stored fits ends the
    "eICU never viewed" status; the manifest records the viewing history.
    """
    commit = assert_addendum_registered(plan_path)
    era = EICU_TEST_ERA
    fits, common = _load(run_dir, ("internal_test", era))
    l1 = cast(Layer1Result, _load_l1(run_dir))
    if frame is None:
        frame = build_eicu_frame()
    era_df = build_eicu_task(frame, featureset).eras[era].reset_index(drop=True)
    _assert_eicu_era_alignment(era, era_df, l1)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = ANCHORS.pairs

    slope_draws = draw_table(fits, common, ARCHS, calibration_slope, n_boot, eras=[era])
    slope_cd = contrast_draws(slope_draws, pairs, [era])
    slope_eq = equivalence_table(slope_cd, (), "slope", featureset)
    slope_eq.insert(1, "metric", "slope")
    slope_eq.to_csv(out_dir / "slope_equivalence.csv", index=False)
    _risk_table(featureset, slope_eq, fits).to_csv(out_dir / "slope_riskscale.csv", index=False)

    citl_draws = draw_table(fits, common, ARCHS, calibration_in_the_large, n_boot, eras=[era])
    citl_cd = contrast_draws(citl_draws, pairs, [era])
    citl_eq = equivalence_table(citl_cd, (ANCHORS.citl_margin, ANCHORS.citl_margin_sensitivity),
                                "logit", featureset)
    citl_eq.insert(1, "metric", "citl")
    citl_eq.to_csv(out_dir / "citl_equivalence.csv", index=False)
    _descriptive(featureset, "citl", citl_cd).to_csv(out_dir / "citl_contrasts.csv", index=False)
    _ici_table(featureset, run_dir, eras=[era]).to_csv(out_dir / "ici_per_fit.csv", index=False)

    hosp_sets: dict[str, SetData] = dict(l1.sets)
    hosp_sets[era] = SetData(l1.sets[era].y, era_df["hospitalid"].to_numpy())
    l1_cd = contrast_draws(
        layer1_draw_table(hosp_sets, l1.preds, ARCHS, [era], n_boot=n_boot_l1), pairs, [era])
    l1_eq = equivalence_table(l1_cd, (), "slope", featureset)
    l1_eq.insert(1, "metric", "slope")
    l1_eq.to_csv(out_dir / "layer1_hospital_slope_equivalence.csv", index=False)

    inputs = {"layer1.pkl": _sha(run_dir / "layer1.pkl"),
              **{p.name: _sha(p) for p in sorted((run_dir / "fits").glob("fit_r*_k*.pkl"))}}
    (out_dir / "manifest.json").write_text(json.dumps({
        "phase": "D", "featureset": featureset, "registration_commit": commit, **code_provenance(),
        "created": datetime.now(timezone.utc).isoformat(), "n_fits": len(fits),
        "n_boot": n_boot, "n_boot_layer1": n_boot_l1, "eicu_read": True,
        "eicu_viewed_before_a1_registration": False,
        "pre_experiment": ("metadata-only feasibility audit on 2026-10-23 read no eICU "
                           "contrast values: Bioengineering/plan/pre-experiment-phase-d-test.md"),
        "stored_layout": ("stored sets are train/val/internal_test/2015 with uniquepid patient "
                          "groups; hospitalid is not stored and is attached to the era from the "
                          "cached eICU frame after asserting subject-id and outcome alignment; "
                          "the internal test stays patient-grouped"),
        "inputs": inputs}, indent=2))
    logger.info("phase D %s written to %s", featureset, out_dir)
