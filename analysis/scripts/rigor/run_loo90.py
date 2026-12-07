"""Recompute the A1.2 fit-level influence with 90% leave-one-out bounds (protocol Section 4).

Writes to a separate directory and checks that every column of the existing
``influence_cells.csv`` is reproduced unchanged (the 90% bounds only add columns).
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from rigor.config import OUTPUT_ROOT
from rigor.governance import assert_code_clean
from rigor.influence_run import changed_columns, run_influence

logger = logging.getLogger("run_loo90")
OLD = OUTPUT_ROOT / "addendum_a1" / "outlier"
NEW = OUTPUT_ROOT / "addendum_a1" / "outlier_loo90"


def _run_dir(db: str, fs: str):  # type: ignore[no-untyped-def]
    return OUTPUT_ROOT / (f"CAL_{fs}_hospital_expire_flag" if db == "MIMIC" else f"eICU_{fs}")


def main() -> None:
    assert_code_clean()
    report = {}
    for db in ("MIMIC", "eICU"):
        for fs in ("F1", "F2"):
            run_influence(db, fs, _run_dir(db, fs), NEW / f"{db}_{fs}")
            old = pd.read_csv(OLD / f"{db}_{fs}" / "influence_cells.csv")
            new = pd.read_csv(NEW / f"{db}_{fs}" / "influence_cells.csv")
            report[f"{db}_{fs}"] = changed_columns(old, new)
            logger.info("%s %s: columns changed vs existing output: %s", db, fs, report[f"{db}_{fs}"])
    (NEW / "comparison_with_existing.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
