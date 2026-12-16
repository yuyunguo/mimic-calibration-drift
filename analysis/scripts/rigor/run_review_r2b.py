"""Addendum A3.2 (descriptive): capacity curves (MIMIC F1/F2), prediction distribution, and
degradation under shift for primary, S15, A3 and their Platt-recalibrated arms.

Writes analysis/outputs/rigor/review_r2/a32_*.csv.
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
from rigor.config import ERAS, OUTPUT_ROOT, PLAN_PATH, SPLITS
from rigor.governance import assert_addendum_registered, assert_code_clean, write_manifest
from rigor.review_r2b import (
    capacity_curves, degradation, fit_set_metrics, net_benefit_table, paired_difference,
    prediction_share, summarize,
)
from rigor.task import build_task

logger = logging.getLogger("run_review_r2b")
OUT = OUTPUT_ROOT / "review_r2"
SENS = OUTPUT_ROOT / "sensitivity"
RUNS = {
    "MIMIC_F1": {"primary": OUTPUT_ROOT / "CAL_F1_hospital_expire_flag",
                 "A3": SENS / "A3_CAL_F1_hospital_expire_flag"},
    "MIMIC_F2": {"primary": OUTPUT_ROOT / "CAL_F2_hospital_expire_flag",
                 "S15": SENS / "S15_CAL_F2_hospital_expire_flag",
                 "A3": SENS / "A3_CAL_F2_hospital_expire_flag"},
    "eICU_F1": {"primary": OUTPUT_ROOT / "eICU_F1", "A3": OUTPUT_ROOT / "a3" / "eICU_F1"},
    "eICU_F2": {"primary": OUTPUT_ROOT / "eICU_F2", "A3": OUTPUT_ROOT / "a3" / "eICU_F2"},
}
PLATT_ARMS = ("primary", "A3")


def _complete(run_dir: Path) -> bool:
    return (run_dir / "layer2_fit_metrics.csv").exists()


def shift_tables(key: str, runs: dict[str, Path], inputs: dict[str, Path]) -> None:
    names = ("internal_test", *ERAS.tests) if key.startswith("MIMIC") else ("internal_test", "2015")
    per_fit, shares, nbs = [], [], []
    for spec, d in runs.items():
        fits, common = _load(d, names)
        nbs.append(net_benefit_table(fits, common, spec))
        per_fit.append(fit_set_metrics(fits, common, spec))
        if spec in PLATT_ARMS:
            per_fit.append(fit_set_metrics(fits, common, f"{spec}+Platt", method="platt"))
        shares.append(prediction_share(fits, common, spec))
        inputs.update({f"{key}/{spec}/{p.name}": p for p in sorted((d / "fits").glob("*.pkl"))})
    pf = pd.concat(per_fit, ignore_index=True)
    pf.to_csv(OUT / f"a32_fit_set_metrics_{key}.csv", index=False)
    pd.concat(shares).to_csv(OUT / f"a32_prediction_share_{key}.csv", index=False)
    nb = pd.concat(nbs, ignore_index=True)
    nb.groupby(["spec", "arch", "set", "threshold"]).agg(
        net_benefit=("net_benefit", "mean"), nb_p2_5=("net_benefit", lambda v: v.quantile(0.025)),
        nb_p97_5=("net_benefit", lambda v: v.quantile(0.975)), treat_all=("treat_all", "mean"),
        n_fits=("net_benefit", "size")).reset_index().to_csv(
        OUT / f"net_benefit_{key}.csv", index=False)
    delta = degradation(pf)
    summarize(delta).to_csv(OUT / f"a32_degradation_{key}.csv", index=False)
    diffs = [paired_difference(delta, s) for s in ("S15", "A3", "A3+Platt", "primary+Platt")
             if s in set(delta["spec"])]
    pd.concat(diffs).to_csv(OUT / f"a32_degradation_diff_{key}.csv", index=False)
    logger.info("%s shift tables done", key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-capacity", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated keys, e.g. eICU_F1,eICU_F2")
    ap.add_argument("--capacity", default="MIMIC_F1,MIMIC_F2",
                    help="keys for capacity curves (A3.2 i; eICU added by A3.2a)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    reg = assert_addendum_registered(PLAN_PATH, "A3.2")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs: dict[str, Path] = {}
    keys = [k for k in args.only.split(",") if k] or list(RUNS)
    for key in keys:
        runs = {s: d for s, d in RUNS[key].items() if _complete(d)}
        if "A3" not in runs:
            logger.warning("%s: A3 run not complete; skipped", key)
            continue
        shift_tables(key, runs, inputs)
    if not args.skip_capacity:
        frames: dict[str, object] = {}
        for key in [k for k in args.capacity.split(",") if k]:
            db, fs = key.split("_")
            if db == "MIMIC":
                frame = frames.setdefault(db, build_mimic_frame())
                task = build_task(frame, "CAL", fs)
            else:
                frame = frames.setdefault(db, build_eicu_frame())
                task = build_eicu_task(frame, fs)
            with open(RUNS[key]["primary"] / "layer1.pkl", "rb") as fh:
                split = pickle.load(fh).split
            capacity_curves(task, split, SPLITS.seed).to_csv(OUT / f"a32_capacity_{key}.csv",
                                                             index=False)
    write_manifest(OUT, f"manifest_a32_{'_'.join(keys)}.json", inputs, addendum="A3.2",
                   registration_commit=reg)
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
