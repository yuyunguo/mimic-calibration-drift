"""Prior-shift decomposition of calibration-in-the-large (Addendum A1.4).

Each fit's predicted log-odds are shifted by logit(era prevalence) - logit(prevalence of the fit's
training partition), then calibration-in-the-large is recomputed. What remains is the part of the
offset that a change in outcome prevalence does not account for. The era prevalence is taken from
the evaluation labels (an oracle correction, for diagnosis only). A constant shift cannot change
the calibration slope, whose intercept is free, so only CITL is reported. No model is refitted.
"""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .evaluate import draw_table
from .influence import central
from .layer1 import SetData
from .layer2 import FitPreds
from .metrics import calibration_in_the_large, to_logit

LEVEL = 0.90
MARGIN = 0.10


def _logit(prev: float) -> float:
    return float(np.log(prev / (1.0 - prev)))


def prior_shift(train_prev: float, era_prev: float) -> float:
    """Log-odds change implied by moving from the training prevalence to the era prevalence."""
    return _logit(era_prev) - _logit(train_prev)


def corrected_citl(y: np.ndarray, p: np.ndarray, train_prev: float) -> float:
    """CITL of ``p`` after shifting its log-odds by the prior shift to the prevalence of ``y``."""
    shift = prior_shift(train_prev, float(np.mean(y)))
    shifted = 1.0 / (1.0 + np.exp(-(to_logit(p) + shift)))
    return calibration_in_the_large(y, shifted)


def _stat(train_prev: float) -> Callable[[np.ndarray, np.ndarray], float]:
    return lambda y, p: corrected_citl(y, p, train_prev)


def train_prevalence(f: FitPreds) -> float:
    return float(np.mean(f.y["train"]))


def corrected_citl_draws(
    fits: Sequence[FitPreds], common: Mapping[str, SetData], archs: Sequence[str],
    eras: Sequence[str], n_boot: int,
) -> dict[tuple[str, str], np.ndarray]:
    """Bootstrap draws of the corrected CITL, array (n_fits, n_boot) per (set, arch).

    One fit at a time, so each fit uses its own training prevalence; the resampling stream of
    :func:`rigor.evaluate.draw_table` is unchanged (seeded by the fit's repeat and fold).
    """
    names = ["internal_test", *eras]
    out = {(n, a): np.empty((len(fits), n_boot)) for n in names for a in archs}
    for i, f in enumerate(fits):
        d = draw_table([f], common, archs, _stat(train_prevalence(f)), n_boot, eras=eras)
        for key, arr in d.items():
            out[key][i] = arr[0]
    return out


def summarize(
    fits: Sequence[FitPreds], common: Mapping[str, SetData], archs: Sequence[str],
    eras: Sequence[str], featureset: str, run: str, n_boot: int,
) -> pd.DataFrame:
    """Raw CITL, prior shift and remainder per (era, architecture), means over fits."""
    draws = corrected_citl_draws(fits, common, archs, eras, n_boot)
    rows = []
    for era in eras:
        for arch in archs:
            raw = np.array([calibration_in_the_large(common[era].y, f.preds[arch][era])
                            for f in fits])
            shift = np.array([prior_shift(train_prevalence(f), float(np.mean(common[era].y)))
                              for f in fits])
            corrected = raw - shift
            lo, hi = central(draws[(era, arch)].ravel(), LEVEL)
            rows.append({"featureset": featureset, "run": run, "era": era, "arch": arch,
                         "n_fits": len(fits), "raw_mean": float(raw.mean()),
                         "shift_mean": float(shift.mean()),
                         "corrected_mean": float(corrected.mean()),
                         "corrected_fit_min": float(corrected.min()),
                         "corrected_fit_max": float(corrected.max()),
                         "corrected_lo": lo, "corrected_hi": hi})
    return pd.DataFrame(rows)


def classify(table: pd.DataFrame, era: str, margin: float = MARGIN) -> str:
    """Wording class for one (feature set, run, era), over all architectures in ``table``.

    consistent_with_prevalence: every 90% interval lies within +-margin.
    beyond_prevalence: some architecture has a point estimate beyond the margin and an interval
    that excludes 0. Otherwise descriptive.
    """
    t = table[table["era"] == era]
    if ((t["corrected_lo"] >= -margin) & (t["corrected_hi"] <= margin)).all():
        return "consistent_with_prevalence"
    beyond = (t["corrected_mean"].abs() > margin) & ((t["corrected_lo"] > 0) | (t["corrected_hi"] < 0))
    return "beyond_prevalence" if beyond.any() else "descriptive"
