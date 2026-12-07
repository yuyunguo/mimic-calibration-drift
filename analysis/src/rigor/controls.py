"""Controls for Addendum A1: refit-noise placebo, logit spike-in, minimum detectable effect.

All controls use stored Layer-1 predictions (five algorithm seeds for RF and GB); nothing is
refit. The spike-in rescales one architecture's logits about zero, which shifts its
recalibration slope by a chosen amount and leaves the recalibration intercept unchanged
(it does change offset-CITL, so it is applied to slope contrasts only).
"""

from __future__ import annotations

from itertools import combinations
from statistics import NormalDist
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit

from .bootstrap import percentile_ci
from .config import BOOT, ERAS
from .evaluate import contrast_draws, contrast_table, layer1_draw_table
from .layer1 import Layer1Result
from .metrics import calibration_slope, to_logit

Mode = Literal["level", "drift"]


def spike_logit(p: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray:
    """Probabilities whose recalibration slope on ``(y, .)`` is the original plus ``delta``.

    Returns ``expit(c * logit(p))`` with ``c = b0 / (b0 + delta)`` and ``b0`` the slope of
    ``(y, p)``. The input arrays are not modified.
    """
    b0 = calibration_slope(y, p)
    if b0 + delta <= 0:
        raise ValueError(f"slope {b0:.3f} + delta {delta} is not positive")
    scaled = (b0 / (b0 + delta)) * to_logit(np.asarray(p, dtype=float))
    return np.asarray(expit(scaled), dtype=float)


def placebo_contrasts(
    l1: Layer1Result, arch: str, eras: Sequence[str] = ERAS.prospective,
    n_boot: int = BOOT.layer1,
) -> pd.DataFrame:
    """A and D contrasts between every pair of algorithm seeds of one architecture (Layer 1).

    Magnitude reference for refit noise, not a formal test.
    """
    seeds = sorted(l1.seed_preds[arch])
    named = {f"{arch}#{s}": l1.seed_preds[arch][s] for s in seeds}
    draws = layer1_draw_table(l1.sets, named, tuple(named), eras, n_boot)
    pairs = tuple((f"{arch}#{a}", f"{arch}#{b}") for a, b in combinations(seeds, 2))
    rows = []
    for (label, era), d in contrast_draws(draws, pairs, eras).items():
        lo, hi = percentile_ci(d, BOOT.alpha)
        rows.append({"arch": arch, "pair": label[2:], "estimand": label[0], "era": era,
                     "estimate": float(np.mean(d)), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def spike_in_check(
    l1: Layer1Result, arch: str, delta: float, mode: Mode, n_boot: int = BOOT.layer1,
    eras: Sequence[str] = ERAS.prospective,
) -> pd.DataFrame:
    """Pre-registered contrasts after shifting ``arch``'s slope by ``delta``.

    ``level`` rescales the internal test set and every era (shifts A, not D); ``drift``
    rescales only the eras (shifts A and D). The Holm outcome is reported, not asserted.
    """
    if mode not in ("level", "drift"):
        raise ValueError(f"Unknown mode: {mode}")
    targets = list(eras) if mode == "drift" else ["internal_test", *eras]
    preds = {a: dict(by_set) for a, by_set in l1.preds.items()}
    for s in targets:
        preds[arch][s] = spike_logit(l1.preds[arch][s], l1.sets[s].y, delta)
    draws = layer1_draw_table(l1.sets, preds, tuple(preds), eras, n_boot)
    pairs = tuple((arch, o) for o in preds if o != arch)
    return contrast_table(draws, pairs=pairs, eras=eras).assign(delta=delta, mode=mode)


def minimum_detectable_effect(
    draws: np.ndarray, power: float = 0.80, alpha: float = 0.05 / 8
) -> float:
    """Analytic minimum detectable effect: ``(z_{1-alpha/2} + z_power) * sd(finite draws)``.

    ``alpha`` defaults to the worst-case first Holm step over the 8 pre-registered contrasts.
    """
    d = np.asarray(draws, dtype=float).ravel()
    d = d[np.isfinite(d)]
    z = NormalDist().inv_cdf
    return float((z(1.0 - alpha / 2.0) + z(power)) * np.std(d, ddof=1))
