"""Secondary analyses on the saved Layer-1 result: diagnostics (Section 11), configuration sweep
and variance decomposition (8.1), mechanism measures (8.3), and shift decomposition (8.4, DV-1)."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

from rigor.cohort_mimic import build_mimic_frame
from rigor.config import OUTPUT_ROOT
from rigor.diagnostics import gb_stage_curves, learning_curves, lr_convergence, rf_growth
from rigor.governance import assert_code_clean, write_manifest
from rigor.robustness import (
    config_sweep, mechanism_table, shift_decomposition, variance_decomposition,
)
from rigor.task import build_task

logger = logging.getLogger("run_secondary")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--featureset", default="F1", choices=["F1", "F2"])
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--skip-learning-curves", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    assert_code_clean()

    task = build_task(build_mimic_frame(), "CAL", args.featureset)
    run_dir = args.run_dir or OUTPUT_ROOT / task.name
    with open(run_dir / "layer1.pkl", "rb") as fh:
        l1 = pickle.load(fh)
    out = run_dir / "secondary"
    out.mkdir(exist_ok=True)

    gb_stage_curves(task, l1.split, l1.tuned["GB"]).to_csv(out / "diag_gb_stages.csv", index=False)
    rf_growth(task, l1.split, l1.tuned["RF"]).to_csv(out / "diag_rf_growth.csv", index=False)
    lr = lr_convergence(task, l1.split, l1.tuned["LR"])
    lr["trajectory"].to_csv(out / "diag_lr_trajectory.csv", index=False)
    lr["path"].to_csv(out / "diag_lr_path.csv", index=False)
    (out / "diag_lr_summary.json").write_text(json.dumps(
        {k: lr[k] for k in ("converged", "n_iter", "grad_max_abs")}, indent=2))
    if not args.skip_learning_curves:
        learning_curves(task, l1.split, l1.tuned, list(l1.tuned)).to_csv(
            out / "diag_learning_curves.csv", index=False)
    logger.info("diagnostics written")

    sweep = config_sweep(task, l1.split)
    sweep.to_csv(out / "sweep_configs.csv", index=False)
    variance_decomposition(sweep).to_csv(out / "sweep_variance_decomposition.csv", index=False)
    logger.info("sweep written (%d configurations)", len(sweep))

    mechanism_table(task, l1.split, l1.tuned["RF"].params, l1.tuned["GB"].params,
                    int(l1.tuned["GB"].rounds or 1)).to_csv(out / "mechanism.csv", index=False)
    shift_decomposition(task, l1.split, l1.preds).to_csv(out / "shift_decomposition.csv",
                                                         index=False)
    logger.info("mechanism and shift decomposition written")
    write_manifest(out, "manifest.json", inputs=[run_dir / "layer1.pkl"], featureset=args.featureset)


if __name__ == "__main__":
    main()
