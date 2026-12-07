"""Run Addendum A1 defect-factorial cells (Layer 1 only) behind the registration guard."""

from __future__ import annotations

import argparse
import logging
import time

from rigor.cohort_mimic import build_mimic_frame
from rigor.config import OUTPUT_ROOT, PLAN_PATH
from rigor.factorial import all_cells, cell_dir, cell_id, cell_spec, summarize_factorial
from rigor.governance import assert_addendum_registered, assert_code_clean
from rigor.runner import run_task
from rigor.sensitivity import build_spec_task

logger = logging.getLogger("run_factorial")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true", help="run only FX_split and report wall time")
    mode.add_argument("--cells", choices=["missing"], help="run every cell without a layer1.pkl")
    mode.add_argument("--summarize", action="store_true", help="Shapley tables from all 16 cells")
    ap.add_argument("--featuresets", default="F1", help="comma-separated, F1 and/or F2")
    ap.add_argument("--n-jobs", type=int, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    logger.info("registration commit %s", assert_addendum_registered(PLAN_PATH))
    if args.summarize:
        for fs in [f for f in args.featuresets.split(",") if f]:
            res = summarize_factorial(fs, OUTPUT_ROOT / "addendum_a1" / fs / "factorial")
            logger.info("%s Shapley:\n%s", fs, res["shapley"].round(4).to_string())
        return
    frame = build_mimic_frame()
    for fs in [f for f in args.featuresets.split(",") if f]:
        cells = [frozenset({"split"})] if args.probe else [
            c for c in all_cells() if not (cell_dir(c, featureset=fs) / "layer1.pkl").exists()]
        for cell in cells:
            spec = cell_spec(cell)
            out = cell_dir(cell, featureset=fs)
            if (out / "layer1.pkl").exists():
                logger.info("skip %s %s (layer1.pkl exists)", fs, cell_id(cell))
                continue
            task = build_spec_task(spec, fs, frame)
            start = time.time()
            run_task(task, out, args.n_jobs, True, spec.archs,
                     grids=spec.grids() if spec.grids else None, pairs=spec.pairs,
                     grouped_split=spec.grouped_split)
            logger.info("%s %s done in %.1f s (n_jobs=%d)", fs, cell_id(cell),
                        time.time() - start, args.n_jobs)

if __name__ == "__main__":
    main()
