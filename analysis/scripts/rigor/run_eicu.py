"""eICU external validation: primary pipeline plus APACHE IVa benchmark, hospital heterogeneity,
hospital-clustered bootstrap, and leave-one-region-out (pre-registration Section 10)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from rigor.cohort_eicu import build_eicu_frame, build_eicu_task
from rigor.config import ARCHS, OUTPUT_ROOT, PLAN_PATH
from rigor.eicu_extras import (
    apache_benchmark, hospital_meta, hospital_slopes, sets_with_hospital_groups,
)
from rigor.evaluate import contrast_table, layer1_draw_table
from rigor.governance import assert_addendum_registered, assert_code_clean
from rigor.layer1 import run_layer1
from rigor.runner import run_task
from rigor.stable import a3_grids

logger = logging.getLogger("run_eicu")
REGIONS = ("Midwest", "Northeast", "South", "West")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--featureset", default="F1", choices=["F1", "F2"])
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--layer1-only", action="store_true")
    ap.add_argument("--skip-loro", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--spec", default="primary", choices=["primary", "A3"],
                    help="A3: dynamics-constrained grids and selection (Addendum A3)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if args.spec == "A3":
        assert_code_clean()
        assert_addendum_registered(PLAN_PATH, "A3")
    frame = build_eicu_frame()
    task = build_eicu_task(frame, args.featureset)
    grids = a3_grids() if args.spec == "A3" else None
    default_dir = (OUTPUT_ROOT / "a3" / task.name) if grids else OUTPUT_ROOT / task.name
    run_dir = args.run_dir or default_dir
    l1, fits = run_task(task, run_dir, args.n_jobs, args.layer1_only, grids=grids)

    apache_benchmark(task, l1.split, l1).to_csv(run_dir / "apache_benchmark.csv", index=False)
    hs = hospital_slopes(task, l1, ARCHS)
    hs.to_csv(run_dir / "hospital_slopes.csv", index=False)
    hospital_meta(hs, ARCHS).to_csv(run_dir / "hospital_meta.csv", index=False)
    hosp_sets = sets_with_hospital_groups(task, l1)
    hosp = contrast_table(layer1_draw_table(hosp_sets, l1.preds, ARCHS, ["2015"]), eras=["2015"])
    hosp.to_csv(run_dir / "layer1_contrasts_hospital_clustered.csv", index=False)
    pat = contrast_table(layer1_draw_table(l1.sets, l1.preds, ARCHS, ["2015"]), eras=["2015"])
    pat.to_csv(run_dir / "layer1_contrasts_patient_clustered.csv", index=False)
    logger.info("hospital-clustered contrasts:\n%s", hosp.round(4).to_string())

    if args.skip_loro:
        return
    rows = []
    for region in REGIONS:
        t = build_eicu_task(frame, args.featureset, exclude_regions=(region,),
                            only_regions=(region,), name=f"{task.name}_LORO_{region}")
        r1 = run_layer1(t, ARCHS, grids=grids, n_jobs=args.n_jobs)
        tab = contrast_table(layer1_draw_table(r1.sets, r1.preds, ARCHS, ["2015"]),
                             eras=["2015"])
        tab.insert(0, "held_out_region", region)
        tab["n_test"] = len(t.eras["2015"])
        rows.append(tab)
        logger.info("LORO %s done", region)
    pd.concat(rows).to_csv(run_dir / "loro_contrasts.csv", index=False)


if __name__ == "__main__":
    main()
