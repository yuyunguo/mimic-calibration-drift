"""Risk-scale value of the 95% single-realization (T1) limits of the within-era RF-GB slope
contrasts (Table 4), using the registered conversion `rigor.addendum.risk_bound`.

Descriptive; plan Section 13 row of 2026-12-16 (risk-scale value of the 95% T1 limits).
Writes analysis/outputs/rigor/review_r2/risk_scale_t1.csv.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from rigor.addendum import _load, risk_bound
from rigor.config import ERAS, OUTPUT_ROOT
from rigor.metrics import EPS

logger = logging.getLogger("risk_scale_t1")
OUT = OUTPUT_ROOT / "review_r2" / "risk_scale_t1.csv"


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows = []
    for fs in ("F1", "F2"):
        run = OUTPUT_ROOT / f"CAL_{fs}_hospital_expire_flag"
        c = pd.read_csv(run / "layer2_contrasts.csv")
        fits, _ = _load(run, ("internal_test", *ERAS.prospective))
        for era in ERAS.prospective:
            r = c[(c.contrast == "A:RF-GB") & (c.era == era)].iloc[0]
            for label, value in (("t1_hi95", r.ci_high), ("t1_lo95", r.ci_low), ("gap_0.19", 0.19)):
                risk = [risk_bound([_logit(f.preds["RF"][era]), _logit(f.preds["GB"][era])],
                                   float(abs(value))) for f in fits]
                rows.append({"featureset": fs, "contrast": "A:RF-GB", "era": era, "limit": label,
                             "slope_value": float(value), "risk_pp": 100 * float(np.mean(risk))})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
