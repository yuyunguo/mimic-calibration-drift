"""Reproducibility canary: rerun Layer 1 / Layer 2 from committed code into a separate directory.

Does not touch stored outputs. Steps: ``layer1`` (refit the fixed split, compare predictions),
``layer2`` (refit the 25 outer fits), ``compare`` (configurations, predictions, fit-level
contrasts against the stored run).
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from rigor.addendum import EICU_TEST_ERA, _load
from rigor.cohort_eicu import build_eicu_frame, build_eicu_task
from rigor.cohort_mimic import build_mimic_frame
from rigor.config import ERAS, FEATURES, OUTPUT_ROOT
from rigor.evaluate import draw_table
from rigor.influence import SEED, cell_summary, per_fit_draws, per_fit_values
from rigor.layer1 import run_layer1
from rigor.layer2 import run_layer2
from rigor.metrics import calibration_slope
from rigor.task import Task, build_task

ARCHS = ("RF", "LR", "GB")
logger = logging.getLogger("run_canary")


def paths(db: str, fs: str) -> tuple[Path, Path]:
    stored = OUTPUT_ROOT / (f"CAL_{fs}_hospital_expire_flag" if db == "MIMIC" else f"eICU_{fs}")
    return stored, OUTPUT_ROOT / "canary" / f"{db}_{fs}"


def eras_of(db: str) -> tuple[str, ...]:
    return ERAS.prospective if db == "MIMIC" else (EICU_TEST_ERA,)


def build(db: str, fs: str) -> Task:
    if db == "MIMIC":
        return build_task(build_mimic_frame(FEATURES.lookback_days), "CAL", fs,
                          "hospital_expire_flag")
    return build_eicu_task(build_eicu_frame(), fs)


def layer1(db: str, fs: str, n_jobs: int) -> None:
    stored, out = paths(db, fs)
    new = run_layer1(build(db, fs), n_jobs=n_jobs)
    with open(stored / "layer1.pkl", "rb") as fh:
        old = pickle.load(fh)
    rows = [{"arch": a, "set": n, "max_abs_dp": float(np.max(np.abs(new.preds[a][n] - old.preds[a][n]))),
             "mean_abs_dp": float(np.mean(np.abs(new.preds[a][n] - old.preds[a][n])))}
            for a in ARCHS for n in old.preds[a]]
    rows += [{"arch": a, "set": "CONFIG", "max_abs_dp": float(new.tuned[a].params == old.tuned[a].params),
              "mean_abs_dp": np.nan} for a in ARCHS]
    pd.DataFrame(rows).to_csv(out / "layer1_comparison.csv", index=False)
    logger.info("%s %s layer1 configs identical: %s; worst max|dp| %.3f", db, fs,
                {a: new.tuned[a].params == old.tuned[a].params for a in ARCHS},
                max(r["max_abs_dp"] for r in rows if r["set"] != "CONFIG"))


def layer2(db: str, fs: str, n_jobs: int) -> None:
    stored, out = paths(db, fs)
    with open(stored / "layer1.pkl", "rb") as fh:
        split = pickle.load(fh).split
    run_layer2(build(db, fs), split, out / "fits", ARCHS, n_jobs=n_jobs)


def compare(db: str, fs: str) -> None:
    stored, out = paths(db, fs)
    eras = eras_of(db)
    old, common = _load(stored, ("internal_test", *eras))
    new = sorted((pickle.load(open(q, "rb")) for q in (out / "fits").glob("fit_r*_k*.pkl")),
                 key=lambda f: (f.repeat, f.fold))
    rows = []
    for fo, fn in zip(old, new):
        assert (fo.repeat, fo.fold) == (fn.repeat, fn.fold)
        d = {a: max(float(np.max(np.abs(fo.preds[a][s] - fn.preds[a][s]))) for s in fo.preds[a])
             for a in ARCHS}
        rows.append({"fit": f"r{fo.repeat}k{fo.fold}", **{f"dp_{a}": d[a] for a in ARCHS},
                     **{f"same_cfg_{a}": fo.tuned[a]["params"] == fn.tuned[a]["params"]
                        for a in ARCHS}})
    cmp = pd.DataFrame(rows)
    cmp.to_csv(out / "fit_comparison.csv", index=False)
    blocks = np.array([f.repeat for f in old])
    res = []
    for label, fits in (("stored", old), ("rerun", new)):
        dr = draw_table(fits, common, ARCHS, calibration_slope, eras=eras)
        for pair in ("RF-GB", "RF-LR", "GB-LR"):
            a, b = pair.split("-")
            for era in eras:
                c = per_fit_values(fits, common, calibration_slope, a, b, era, "A")
                s = cell_summary(c, per_fit_draws(dr, a, b, era, "A"), blocks, SEED, 4000)
                res.append({"run": label, "pair": pair, "era": era, "mean": s["mean"],
                            "median": s["median"], "t1_hi_95": s["t1_hi_95"],
                            "t2a_lo_95": s["t2a_lo_95"], "t2a_hi_95": s["t2a_hi_95"],
                            "n_flagged": s["n_flagged"], "flagged": s["flagged_fits"]})
    pd.DataFrame(res).to_csv(out / "contrast_comparison.csv", index=False)
    logger.info("%s %s identical configs: %s", db, fs,
                {a: int(cmp[f"same_cfg_{a}"].sum()) for a in ARCHS})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", choices=["MIMIC", "eICU"], required=True)
    ap.add_argument("--featureset", choices=["F1", "F2"], required=True)
    ap.add_argument("--step", choices=["layer1", "layer2", "compare", "all"], required=True)
    ap.add_argument("--n-jobs", type=int, default=10)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    paths(a.db, a.featureset)[1].mkdir(parents=True, exist_ok=True)
    if a.step in ("layer1", "all"):
        layer1(a.db, a.featureset, a.n_jobs)
    if a.step in ("layer2", "all"):
        layer2(a.db, a.featureset, a.n_jobs)
    if a.step in ("compare", "all"):
        compare(a.db, a.featureset)
