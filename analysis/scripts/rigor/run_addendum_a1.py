"""Run Addendum A1 phases on stored outputs (registration is checked before any work)."""

from __future__ import annotations

import argparse
import logging

from rigor.addendum import (
    run_phase_a, run_phase_b, run_phase_d, summarize_phase_a, summarize_phase_d,
)
from rigor.config import OUTPUT_ROOT
from rigor.governance import assert_code_clean

logger = logging.getLogger("run_addendum_a1")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", required=True, choices=["A", "B", "D"])
    ap.add_argument("--featuresets", default="F1,F2")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()
    fss = [f for f in args.featuresets.split(",") if f]
    root = OUTPUT_ROOT / "addendum_a1"
    for fs in fss:
        if args.phase == "D":
            run_phase_d(fs, OUTPUT_ROOT / f"eICU_{fs}", root / f"eICU_{fs}")
            continue
        run = OUTPUT_ROOT / f"CAL_{fs}_hospital_expire_flag"
        if args.phase == "A":
            run_phase_a(fs, run, root / fs)
        else:
            run_phase_b(fs, run, root / fs)
    if args.phase == "A":
        summary = summarize_phase_a(root, fss)
        logger.info("IUT summary:\n%s", summary.round(4).to_string())
    if args.phase == "D":
        summary = summarize_phase_d(root, [f"eICU_{fs}" for fs in fss])
        logger.info("eICU IUT summary:\n%s", summary.round(4).to_string())


if __name__ == "__main__":
    main()
