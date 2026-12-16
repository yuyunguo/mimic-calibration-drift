"""Drift contrasts of the primary specification with the outer-fold held-out data as the
reference instead of the internal test set (descriptive; plan Section 13 row of 2026-12-16).

Uses the per-fit metrics of addendum A3.2 (`a32_fit_set_metrics_*.csv`); mean over the 25 fits of
(era slope - reference slope) for one architecture minus that for the other. No resampling.
Writes analysis/outputs/rigor/review_r2/drift_reference.csv.
"""

from __future__ import annotations

import logging

import pandas as pd

from rigor.config import ERAS, OUTPUT_ROOT

logger = logging.getLogger("drift_reference")
R2 = OUTPUT_ROOT / "review_r2"
PAIRS = (("RF", "GB"), ("RF", "LR"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = []
    for fs in ("F1", "F2"):
        m = pd.read_csv(R2 / f"a32_fit_set_metrics_MIMIC_{fs}.csv")
        m = m[m.spec == "primary"].pivot_table(index=["repeat", "fold", "set"], columns="arch",
                                               values="slope")
        for ref in ("internal_test", "heldout"):
            base = m.xs(ref, level="set")
            for era in ERAS.prospective:
                change = m.xs(era, level="set") - base
                for a, b in PAIRS:
                    rows.append({"featureset": fs, "reference": ref, "era": era,
                                 "contrast": f"D:{a}-{b}",
                                 "estimate": float((change[a] - change[b]).mean()),
                                 "ref_slope_" + a: float(base[a].mean()),
                                 "ref_slope_" + b: float(base[b].mean())})
    pd.DataFrame(rows).to_csv(R2 / "drift_reference.csv", index=False)
    logger.info("wrote %s", R2 / "drift_reference.csv")


if __name__ == "__main__":
    main()
