"""Random-effects meta-analysis across hospitals (REML, Hartung-Knapp-Sidik-Jonkman interval).

Used for the eICU per-hospital calibration slopes (pre-registration Section 10). Returns the pooled
effect, between-hospital variance tau^2, I^2, and a 95% prediction interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MetaResult:
    k: int
    mu: float
    ci_low: float
    ci_high: float
    tau2: float
    i2: float
    pi_low: float
    pi_high: float
    q: float


def _reml_tau2(y: np.ndarray, v: np.ndarray, iters: int = 500, tol: float = 1e-10) -> float:
    """REML tau^2 by the fixed-point update of the restricted likelihood score equation."""
    tau2 = max(float(np.var(y, ddof=1) - v.mean()), 0.0)
    for _ in range(iters):
        w = 1.0 / (v + tau2)
        mu = (w * y).sum() / w.sum()
        new = max((w ** 2 * ((y - mu) ** 2 - v)).sum() / (w ** 2).sum() + 1.0 / w.sum(), 0.0)
        done = abs(new - tau2) < tol
        tau2 = new
        if done:
            break
    return float(tau2)


def random_effects(effects: Sequence[float], variances: Sequence[float]) -> MetaResult:
    """Pool ``effects`` with sampling ``variances``."""
    y, v = np.asarray(effects, float), np.asarray(variances, float)
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    if k < 3:
        raise ValueError("Need at least 3 studies for a random-effects meta-analysis")
    w_fixed = 1.0 / v
    mu_fixed = (w_fixed * y).sum() / w_fixed.sum()
    q = float((w_fixed * (y - mu_fixed) ** 2).sum())
    tau2 = _reml_tau2(y, v)
    w = 1.0 / (v + tau2)
    mu = float((w * y).sum() / w.sum())
    hk_var = float((w * (y - mu) ** 2).sum() / ((k - 1) * w.sum()))
    se_hk = np.sqrt(max(hk_var, 1.0 / w.sum()))
    t = stats.t.ppf(0.975, k - 1)
    pi_half = stats.t.ppf(0.975, k - 2) * np.sqrt(tau2 + se_hk ** 2)
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return MetaResult(k, mu, mu - t * se_hk, mu + t * se_hk, tau2, i2, mu - pi_half,
                      mu + pi_half, q)
