"""Addendum A3 (peer-review round 2): training diagnostics, generalization gaps and the decision
rule, from the stored primary, S15 and A3 runs.

Writes analysis/outputs/rigor/review_r2/. Refits only the single-split diagnostic models.
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import pandas as pd

from rigor.addendum import _load
from rigor.cohort_eicu import build_eicu_frame, build_eicu_task
from rigor.cohort_mimic import build_mimic_frame
from rigor.config import ARCHS, OUTPUT_ROOT, PLAN_PATH
from rigor.diagnostics import gb_stage_curves, learning_curves, lr_convergence, rf_growth
from rigor.governance import assert_addendum_registered, assert_code_clean, write_manifest
from rigor.influence_run import draw_eras
from rigor.review_r1 import base_rate_accuracy, fit_exclusion_bounds
from rigor.review_r2 import decision_rule, fit_gaps, gap_summary, selection_summary
from rigor.stable import A3
from rigor.task import Task, build_task

logger = logging.getLogger("run_review_r2")

OUT = OUTPUT_ROOT / "review_r2"
PRIMARY = {"F1": OUTPUT_ROOT / "CAL_F1_hospital_expire_flag",
           "F2": OUTPUT_ROOT / "CAL_F2_hospital_expire_flag"}
S15 = {"F2": OUTPUT_ROOT / "sensitivity" / "S15_CAL_F2_hospital_expire_flag"}
A3_RUNS = {fs: OUTPUT_ROOT / "sensitivity" / f"A3_CAL_{fs}_hospital_expire_flag"
           for fs in ("F1", "F2")}
EICU_PRIMARY = {fs: OUTPUT_ROOT / f"eICU_{fs}" for fs in ("F1", "F2")}
EICU_A3 = {fs: OUTPUT_ROOT / "a3" / f"eICU_{fs}" for fs in ("F1", "F2")}


def diagnostics(task: Task, run_dir: Path, label: str, max_rounds: int) -> list[Path]:
    """Single-split curves for the run's Layer-1 configurations (train, validation, OOB)."""
    with open(run_dir / "layer1.pkl", "rb") as fh:
        l1 = pickle.load(fh)
    y_tr = task.dev.iloc[l1.split.train][task.y_col].to_numpy()
    y_va = task.dev.iloc[l1.split.val][task.y_col].to_numpy()
    thr = float(y_tr.mean())
    base = {"train": base_rate_accuracy(y_tr), "oob": base_rate_accuracy(y_tr),
            "val": base_rate_accuracy(y_va)}
    gb = gb_stage_curves(task, l1.split, l1.tuned["GB"], threshold=thr, max_rounds=max_rounds)
    rf = rf_growth(task, l1.split, l1.tuned["RF"], threshold=thr)
    for df in (gb, rf):
        df["threshold"] = thr
        df["base_rate_accuracy"] = df["set"].map(base)
    lr = lr_convergence(task, l1.split, l1.tuned["LR"])
    lc = learning_curves(task, l1.split, l1.tuned, ARCHS)
    paths = [OUT / f"diag_{k}_{label}.csv" for k in ("gb_stages", "rf_growth", "lr_path",
                                                      "lr_trajectory", "learning")]
    gb.to_csv(paths[0], index=False)
    rf.to_csv(paths[1], index=False)
    lr["path"].to_csv(paths[2], index=False)
    lr["trajectory"].assign(converged=lr["converged"], n_iter=lr["n_iter"],
                            grad_max_abs=lr["grad_max_abs"]).to_csv(paths[3], index=False)
    lc.to_csv(paths[4], index=False)
    pd.DataFrame([{"arch": a, "params": str(t.params), "rounds": t.rounds,
                   "cv_logloss": t.cv_logloss} for a, t in l1.tuned.items()]
                 ).to_csv(OUT / f"diag_selected_{label}.csv", index=False)
    logger.info("diagnostics %s done", label)
    return paths


def gaps(runs: dict[str, Path], label: str) -> pd.DataFrame:
    frames = [fit_gaps(pd.read_csv(d / "layer2_fit_metrics.csv"), spec)
              for spec, d in runs.items() if (d / "layer2_fit_metrics.csv").exists()]
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / f"fit_gaps_{label}.csv", index=False)
    gap_summary(out).to_csv(OUT / f"gap_summary_{label}.csv", index=False)
    return out


def bounds(run_dir: Path, fs: str) -> pd.DataFrame:
    fits, common = _load(run_dir, ("internal_test", *draw_eras("MIMIC")))
    return fit_exclusion_bounds(fits, common, fs, exclude=None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-diagnostics", action="store_true")
    ap.add_argument("--skip-eicu", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    reg = assert_addendum_registered(PLAN_PATH, "A3")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, Path] = {}
    frame = build_mimic_frame()
    for fs in ("F1", "F2"):
        task = build_task(frame, "CAL", fs)
        runs = {"primary": PRIMARY[fs], **({"S15": S15[fs]} if fs in S15 else {}),
                "A3": A3_RUNS[fs]}
        gaps(runs, f"MIMIC_{fs}")
        selection_summary(pd.read_csv(A3_RUNS[fs] / "layer2_selected.csv")).to_csv(
            OUT / f"a3_selection_MIMIC_{fs}.csv", index=False)
        b_p, b_a = bounds(PRIMARY[fs], fs), bounds(A3_RUNS[fs], fs)
        b_p.to_csv(OUT / f"bounds_primary_MIMIC_{fs}.csv", index=False)
        b_a.to_csv(OUT / f"bounds_a3_MIMIC_{fs}.csv", index=False)
        dec = decision_rule(
            {"contrasts": pd.read_csv(PRIMARY[fs] / "layer2_contrasts.csv"), "bounds": b_p},
            {"contrasts": pd.read_csv(A3_RUNS[fs] / "layer2_contrasts.csv"), "bounds": b_a})
        dec.to_csv(OUT / f"decision_MIMIC_{fs}.csv", index=False)
        logger.info("decision rule %s:\n%s", fs, dec.to_string())
        for spec, d in runs.items():
            inputs[f"MIMIC_{fs}/{spec}/layer2_fit_metrics.csv"] = d / "layer2_fit_metrics.csv"
            inputs[f"MIMIC_{fs}/{spec}/layer2_contrasts.csv"] = d / "layer2_contrasts.csv"
        if not args.skip_diagnostics:
            diagnostics(task, A3_RUNS[fs], f"A3_MIMIC_{fs}", A3.gb_max_rounds)
    if not args.skip_eicu:
        eframe = build_eicu_frame()
        for fs in ("F1", "F2"):
            task = build_eicu_task(eframe, fs)
            runs = {"primary": EICU_PRIMARY[fs], "A3": EICU_A3[fs]}
            gaps(runs, f"eICU_{fs}")
            selection_summary(pd.read_csv(EICU_A3[fs] / "layer2_selected.csv")).to_csv(
                OUT / f"a3_selection_eICU_{fs}.csv", index=False)
            for name in ("layer2_contrasts.csv", "layer1_contrasts_hospital_clustered.csv",
                         "loro_contrasts.csv", "apache_benchmark.csv"):
                both = [pd.read_csv(d / name).assign(spec=spec) for spec, d in runs.items()]
                pd.concat(both).to_csv(OUT / f"eicu_{fs}_{name}", index=False)
                for spec, d in runs.items():
                    inputs[f"eICU_{fs}/{spec}/{name}"] = d / name
            if not args.skip_diagnostics:
                diagnostics(task, EICU_A3[fs], f"A3_eICU_{fs}", A3.gb_max_rounds)
    write_manifest(OUT, "manifest.json", inputs, addendum="A3", registration_commit=reg)
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
