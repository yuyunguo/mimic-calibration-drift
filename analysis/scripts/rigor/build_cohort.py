"""Build and cache the MIMIC-IV admission-level frame, then print covariate-only descriptions."""

from __future__ import annotations

import argparse
import logging

from rigor.cohort_mimic import build_mimic_frame
from rigor.design import assert_no_patient_spans_eras, assign_era, describe_design

logger = logging.getLogger("build_cohort")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookback-days", type=int, default=365)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    df = build_mimic_frame(args.lookback_days, refresh=args.refresh)
    logger.info("frame: %d admissions, %d patients", len(df), df["subject_id"].nunique())
    for design in ("CAL", "AYG", "EST"):
        sub = assign_era(df, design)
        assert_no_patient_spans_eras(sub) if design != "EST" else None
        print(f"\n== {design} ==")
        print(describe_design(sub).round(2).to_string())


if __name__ == "__main__":
    main()
