"""Run the A1.2 plausibility audit and the S13 value-handling sensitivities (MIMIC F2, Layer 1)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from rigor.cohort_mimic import build_mimic_frame
from rigor.config import ERAS, FEATURES, OUTPUT_ROOT, PLAN_PATH
from rigor.governance import assert_addendum_registered, assert_code_clean
from rigor.plausibility import audit_table, range_summary
from rigor.s13 import run_s13
from rigor.task import build_task

ROOT = OUTPUT_ROOT / "addendum_a1" / "outlier"
logger = logging.getLogger("run_s13")


def audit(frame: pd.DataFrame) -> None:
    out = ROOT / "plausibility"
    out.mkdir(parents=True, exist_ok=True)
    for fs in ("F1", "F2"):
        task = build_task(frame, "CAL", fs, "hospital_expire_flag")
        frames = {ERAS.train: task.dev, **task.eras}
        if fs == "F2":
            audit_table(frames, FEATURES.clip_ranges).to_csv(out / "audit_F2.csv", index=False)
        range_summary(frames, ["age", "n_prior_adm", "charlson_prior"]).to_csv(
            out / f"range_F1cols_{fs}.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", choices=["audit", "s13", "all"], default="all")
    ap.add_argument("--run-dir", type=Path, default=OUTPUT_ROOT / "CAL_F2_hospital_expire_flag",
                    help="primary MIMIC F2 run whose Layer 1 predictions S13_0 is checked against")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    assert_addendum_registered(PLAN_PATH, "A1.2")
    ROOT.mkdir(parents=True, exist_ok=True)
    frame = build_mimic_frame(FEATURES.lookback_days)
    if args.step in ("audit", "all"):
        audit(frame)
    if args.step in ("s13", "all"):
        run_s13(args.run_dir, ROOT / "S13", frame=frame)


if __name__ == "__main__":
    main()
