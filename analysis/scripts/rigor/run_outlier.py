"""Run Addendum A1.2 analyses on stored outputs (registration is checked before any work)."""

from __future__ import annotations

import argparse
import logging
import pickle

import pandas as pd

from rigor.addendum import ARCHS, EICU_TEST_ERA, _load
from rigor.config import ERAS, OUTPUT_ROOT, PLAN_PATH
from rigor.governance import assert_addendum_registered, assert_code_clean
from rigor.influence import SEED, central
from rigor.influence_extras import (
    hospital_loo, leverage_share, shared_resample_t2, slope98,
)
from rigor.influence_run import run_influence
from rigor.metrics import calibration_slope

logger = logging.getLogger("run_outlier")
ROOT = OUTPUT_ROOT / "addendum_a1" / "outlier"


def _run_dir(db: str, fs: str):  # type: ignore[no-untyped-def]
    return OUTPUT_ROOT / (f"CAL_{fs}_hospital_expire_flag" if db == "MIMIC" else f"eICU_{fs}")


def fit_level() -> None:
    for db in ("MIMIC", "eICU"):
        for fs in ("F1", "F2"):
            run_influence(db, fs, _run_dir(db, fs), ROOT / f"{db}_{fs}")


def validate_t2a() -> None:
    """Shared-resample check on estimands A and D, MIMIC F2 slope, RF-GB, both prospective eras."""
    cells = pd.read_csv(ROOT / "MIMIC_F2" / "influence_cells.csv")
    rows = []
    fits, common = _load(_run_dir("MIMIC", "F2"), ("internal_test", *ERAS.prospective))
    for est in ("A", "D"):
        for era in ERAS.prospective:
            reps, ref = shared_resample_t2(fits, common, calibration_slope, "RF", "GB", era,
                                           n_rep=500, seed=SEED + 900, estimand=est)
            lo, hi = central(reps, 0.95)
            c = cells[(cells.metric == "slope") & (cells.pair == "RF-GB") & (cells.estimand == est)
                      & (cells.era == era)].iloc[0]
            w_shared, w_t2a = hi - lo, c.t2a_hi_95 - c.t2a_lo_95
            rows.append({"estimand": est, "era": era, "mean": ref, "shared_lo": lo,
                         "shared_hi": hi, "t2a_lo": c.t2a_lo_95, "t2a_hi": c.t2a_hi_95,
                         "width_shared": w_shared, "width_t2a": w_t2a,
                         "t2a_too_narrow": bool(w_t2a < 0.9 * w_shared)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "t2a_validation.csv", index=False)
    logger.info("T2a validation:\n%s", out.round(4).to_string())


def patient_level() -> None:
    rows = []
    for db in ("MIMIC", "eICU"):
        for fs in ("F1", "F2"):
            with open(_run_dir(db, fs) / "layer1.pkl", "rb") as fh:
                l1 = pickle.load(fh)
            names = ["internal_test", *(ERAS.tests if db == "MIMIC" else (EICU_TEST_ERA,))]
            for n in names:
                preds = {a: l1.preds[a][n] for a in ARCHS}
                s = slope98(l1.sets[n].y, preds)
                for a in ARCHS:
                    rows.append({"database": db, "featureset": fs, "set": n, "arch": a,
                                 "slope": s["slope"][a], "slope98": s["slope98"][a],  # type: ignore[index]
                                 "n_kept": s["n_kept"], "leverage_share": leverage_share(preds[a])})
    ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "slope98_leverage.csv", index=False)


def hospitals() -> None:
    for fs in ("F1", "F2"):
        h = pd.read_csv(_run_dir("eICU", fs) / "hospital_slopes.csv")
        out = hospital_loo(h)
        out.insert(0, "featureset", fs)
        out.to_csv(ROOT / f"hospital_loo_{fs}.csv", index=False)
        logger.info("%s: k=%d flagged=%d", fs, len(out), int(out["flag"].sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", required=True,
                    choices=["fit", "validate", "patient", "hospital", "all"])
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    assert_addendum_registered(PLAN_PATH, "A1.2")
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.step in ("fit", "all"):
        fit_level()
    if args.step in ("validate", "all"):
        validate_t2a()
    if args.step in ("patient", "all"):
        patient_level()
    if args.step in ("hospital", "all"):
        hospitals()


if __name__ == "__main__":
    main()
