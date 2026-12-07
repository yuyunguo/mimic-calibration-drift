"""Primary MIMIC-IV analysis: Layer 1, Layer 2, and the pre-registered contrasts.

Resumable: finished Layer-2 fits are read from the run directory instead of being refit.
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path

import pandas as pd

from rigor.cohort_mimic import build_mimic_frame
from rigor.config import ARCHS, ERAS, OUTPUT_ROOT
from rigor.evaluate import contrast_table, fit_point_table, point_table, slope_draw_table
from rigor.layer1 import run_layer1
from rigor.layer2 import run_layer2
from rigor.runlog import write_run_metadata
from rigor.task import build_task

logger = logging.getLogger("run_mimic")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--design", default="CAL", choices=["CAL", "AYG", "EST"])
    ap.add_argument("--featureset", default="F1", choices=["F1", "F2"])
    ap.add_argument("--outcome", default="hospital_expire_flag")
    ap.add_argument("--one-per-patient", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=10)
    ap.add_argument("--layer1-only", action="store_true")
    ap.add_argument("--run-dir", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    task = build_task(build_mimic_frame(), args.design, args.featureset, args.outcome,
                      args.one_per_patient)
    run_dir = args.run_dir or OUTPUT_ROOT / task.name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(run_dir, task)
    logger.info("task %s: dev=%d eras=%s", task.name, len(task.dev),
                {e: len(d) for e, d in task.eras.items()})

    l1 = run_layer1(task, n_jobs=args.n_jobs)
    common = {n: l1.sets[n] for n in ("internal_test", *ERAS.tests)}
    all_sets = {**common, "train": l1.sets["train"], "val": l1.sets["val"]}
    point_table(l1.preds, all_sets, "layer1").to_csv(run_dir / "layer1_metrics.csv", index=False)
    pd.DataFrame([{"arch": a, "params": str(t.params), "rounds": t.rounds,
                   "cv_logloss": t.cv_logloss} for a, t in l1.tuned.items()]
                 ).to_csv(run_dir / "layer1_selected.csv", index=False)
    pd.DataFrame([r for t in l1.tuned.values() for r in
                  [{"arch": t.arch, **row} for row in t.table]]
                 ).to_csv(run_dir / "layer1_grid_table.csv", index=False)
    with open(run_dir / "layer1.pkl", "wb") as fh:
        pickle.dump(l1, fh)
    if args.layer1_only:
        return

    fits = run_layer2(task, l1.split, run_dir / "fits", ARCHS, n_jobs=args.n_jobs)
    fit_point_table(fits, common).to_csv(run_dir / "layer2_fit_metrics.csv", index=False)
    pd.DataFrame([{"repeat": f.repeat, "fold": f.fold, "arch": a, **info}
                  for f in fits for a, info in f.tuned.items()]
                 ).to_csv(run_dir / "layer2_selected.csv", index=False)
    draws = slope_draw_table(fits, common, ARCHS)
    contrasts = contrast_table(draws)
    contrasts.to_csv(run_dir / "layer2_contrasts.csv", index=False)
    logger.info("contrasts:\n%s", contrasts.round(4).to_string())
    for method in ("platt", "iso"):
        fit_point_table(fits, common, method).to_csv(
            run_dir / f"layer2_fit_metrics_{method}.csv", index=False)
        cal_tab = contrast_table(slope_draw_table(fits, common, ARCHS, method=method))
        cal_tab.to_csv(run_dir / f"layer2_contrasts_{method}.csv", index=False)
        logger.info("dev-time %s recalibration contrasts:\n%s", method,
                    cal_tab.round(4).to_string())


if __name__ == "__main__":
    main()
