"""Addendum A2 (peer-review round 1), items ii-v, plus threshold diagnostics (item iii).

Writes analysis/outputs/rigor/review_r1/ from stored predictions and the cached cohort frame.
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import pandas as pd

from rigor.addendum import _load
from rigor.cohort_mimic import build_mimic_frame
from rigor.config import OUTPUT_ROOT, PLAN_PATH
from rigor.diagnostics import gb_stage_curves, rf_growth
from rigor.governance import assert_addendum_registered, assert_code_clean, write_manifest
from rigor.influence_run import draw_eras
from rigor.review_r1 import (
    base_rate_accuracy, bound_displacement_by_stratum, bounds_from_influence,
    cohort_characteristics, fit_exclusion_bounds, missingness, risk_strata,
)
from rigor.task import build_task

logger = logging.getLogger("run_review_r1")

RUNS = {"F1": OUTPUT_ROOT / "CAL_F1_hospital_expire_flag",
        "F2": OUTPUT_ROOT / "CAL_F2_hospital_expire_flag"}
S15_RUN = OUTPUT_ROOT / "sensitivity" / "S15_CAL_F2_hospital_expire_flag"
INFLUENCE = OUTPUT_ROOT / "addendum_a1" / "outlier_loo90" / "MIMIC_{fs}" / "influence_cells.csv"


def _diagnostics(task, run_dir: Path, out: Path, label: str) -> list[Path]:
    with open(run_dir / "layer1.pkl", "rb") as fh:
        l1 = pickle.load(fh)
    y_tr = task.dev.iloc[l1.split.train][task.y_col].to_numpy()
    thr = float(y_tr.mean())
    gb = gb_stage_curves(task, l1.split, l1.tuned["GB"], threshold=thr)
    rf = rf_growth(task, l1.split, l1.tuned["RF"], threshold=thr)
    y_va = task.dev.iloc[l1.split.val][task.y_col].to_numpy()
    for df in (gb, rf):
        df["threshold"] = thr
        df["base_rate_accuracy"] = df["set"].map(
            {"train": base_rate_accuracy(y_tr), "oob": base_rate_accuracy(y_tr),
             "val": base_rate_accuracy(y_va)})
    paths = [out / f"diag_gb_stages_{label}.csv", out / f"diag_rf_growth_{label}.csv"]
    gb.to_csv(paths[0], index=False)
    rf.to_csv(paths[1], index=False)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-diagnostics", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    reg = assert_addendum_registered(PLAN_PATH, "A2")
    out = OUTPUT_ROOT / "review_r1"
    out.mkdir(parents=True, exist_ok=True)
    frame = build_mimic_frame()
    inputs: dict[str, Path] = {}

    for fs, run_dir in RUNS.items():
        task = build_task(frame, "CAL", fs)
        cohort_characteristics(task).to_csv(out / f"characteristics_{fs}.csv")
        missingness(task).to_csv(out / f"missingness_{fs}.csv")
        fits, common = _load(run_dir, ("internal_test", *draw_eras("MIMIC")))
        risk_strata(fits, common, fs).to_csv(out / f"risk_strata_{fs}.csv", index=False)
        cells = pd.read_csv(Path(str(INFLUENCE).format(fs=fs)))
        bounds = {**bounds_from_influence(cells, fs, level=95), **bounds_from_influence(cells, fs, level=90)}
        bound_displacement_by_stratum(fits, fs, bounds).to_csv(
            out / f"bound_displacement_{fs}.csv", index=False)
        inputs[f"influence_{fs}"] = Path(str(INFLUENCE).format(fs=fs))
        inputs.update({f"{fs}/{p.name}": p for p in sorted((run_dir / "fits").glob("*.pkl"))})
        if fs == "F2":
            fit_exclusion_bounds(fits, common, fs).to_csv(out / "fit_exclusion_F2.csv", index=False)
        if not args.skip_diagnostics:
            _diagnostics(task, run_dir, out, fs)
        logger.info("%s done", fs)

    s15_fits, s15_common = _load(S15_RUN, ("internal_test", *draw_eras("MIMIC")))
    fit_exclusion_bounds(s15_fits, s15_common, "F2", exclude=None).to_csv(
        out / "s15_bounds_F2.csv", index=False)
    inputs.update({f"S15/{p.name}": p for p in sorted((S15_RUN / "fits").glob("*.pkl"))})
    if not args.skip_diagnostics and S15_RUN.exists():
        _diagnostics(build_task(frame, "CAL", "F2"), S15_RUN, out, "S15_F2")
        inputs["S15/layer1.pkl"] = S15_RUN / "layer1.pkl"
    write_manifest(out, "manifest.json", inputs, addendum="A2", registration_commit=reg)
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
