"""Map a calibration-slope bound to a predicted-risk displacement (Addendum A1).

A slope difference of ``delta`` between two models shifts a patient's predicted risk by an
amount that depends on how far the patient's logit sits from the mean. Centering at the mean
logit isolates the slope effect from the intercept (CITL) effect. Values are probabilities
(0.01 = 1 percentage point).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.special import expit


def risk_displacement(logit: np.ndarray, delta: float) -> float:
    """Mean ``|expit(l + delta * (l - mean(l))) - expit(l)|`` over the logits ``l``."""
    lg = np.asarray(logit, dtype=float)
    return float(np.mean(np.abs(expit(lg + delta * (lg - lg.mean())) - expit(lg))))


def risk_bound(logits: Sequence[np.ndarray], slope_bound: float) -> float:
    """Conservative displacement for a slope bound: the maximum over the supplied logit
    vectors (use both architectures of a pair) and over both signs of the bound."""
    b = abs(slope_bound)
    return max(risk_displacement(lg, s * b) for lg in logits for s in (1.0, -1.0))
