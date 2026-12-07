"""Development-time recalibration (pre-registration Section 8.2).

Calibrators are fitted on out-of-fold or validation predictions only, then applied unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression

from .metrics import platt_fit, to_logit

Method = Literal["platt", "iso"]
METHODS: tuple[Method, ...] = ("platt", "iso")


@dataclass(frozen=True)
class Calibrator:
    """A fitted monotone map from raw to calibrated probability."""

    method: Method
    apply: Callable[[np.ndarray], np.ndarray]


def fit_calibrator(method: Method, p: np.ndarray, y: np.ndarray) -> Calibrator:
    """Fit Platt scaling or isotonic regression on (p, y)."""
    if method == "platt":
        a, b = platt_fit(y, p)

        def apply_platt(q: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + np.exp(-(a + b * to_logit(q))))

        return Calibrator("platt", apply_platt)
    if method == "iso":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return Calibrator("iso", lambda q: np.clip(iso.predict(q), 1e-6, 1 - 1e-6))
    raise ValueError(f"Unknown calibration method: {method}")


def calibrate_sets(
    methods: Sequence[Method], p_fit: np.ndarray, y_fit: np.ndarray,
    preds: dict[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    """method -> set -> calibrated probabilities."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for m in methods:
        cal = fit_calibrator(m, p_fit, y_fit)
        out[m] = {name: cal.apply(p) for name, p in preds.items()}
    return out
