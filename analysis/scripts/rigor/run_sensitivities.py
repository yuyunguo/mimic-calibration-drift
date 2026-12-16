"""Run pre-registered sensitivity analyses (Section 9) through the shared pipeline."""

from __future__ import annotations

import argparse
import logging

from rigor.cohort_mimic import build_mimic_frame
from rigor.config import OUTPUT_ROOT, PLAN_PATH
from rigor.governance import assert_addendum_registered, assert_code_clean
from rigor.runner import run_task
from rigor.sensitivity import SPECS, build_spec_task, select_featuresets

logger = logging.getLogger("run_sensitivities")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="comma-separated ids, e.g. S2,S3 (default: all)")
    ap.add_argument("--featuresets", default="F1,F2,F1+",
                    help="comma-separated; a requested spec must allow at least one")
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--layer1-only", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    wanted = [s for s in args.only.split(",") if s] or list(SPECS)
    if "A3" in wanted:
        assert_addendum_registered(PLAN_PATH, "A3")
    frames: dict[int, object] = {}
    for sid in wanted:
        spec = SPECS[sid]
        frame = frames.setdefault(spec.lookback_days, build_mimic_frame(spec.lookback_days))
        for fs in select_featuresets(spec, args.featuresets.split(",")):
            task = build_spec_task(spec, fs, frame)
            logger.info("== %s %s: %s", sid, fs, spec.description)
            run_task(task, OUTPUT_ROOT / "sensitivity" / task.name, args.n_jobs,
                     args.layer1_only, spec.archs, grids=spec.grids() if spec.grids else None,
                     pairs=spec.pairs, grouped_split=spec.grouped_split)


if __name__ == "__main__":
    main()
