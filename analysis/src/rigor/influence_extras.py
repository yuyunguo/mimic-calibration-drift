"""Patient-level (slope98, leverage share), site-level (hospital leave-one-out) influence and
the shared-resample check of the T2a interval (Addendum A1.2, protocol L3, L4, L5 validation)."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .bootstrap import GroupResampler
from .layer1 import SetData
from .layer2 import FitPreds
from .meta import random_effects
from .metrics import calibration_slope, to_logit


def slope98(y: np.ndarray, preds: Mapping[str, np.ndarray]) -> dict[str, object]:
    """Slope on the central 98% of the architecture-mean logit (one subset for all models)."""
    mean_l = np.mean([to_logit(p) for p in preds.values()], axis=0)
    lo, hi = np.quantile(mean_l, [0.01, 0.99])
    keep = (mean_l >= lo) & (mean_l <= hi)
    return {"n_kept": int(keep.sum()),
            "slope": {a: calibration_slope(y, p) for a, p in preds.items()},
            "slope98": {a: calibration_slope(y[keep], p[keep]) for a, p in preds.items()}}


def leverage_share(p: np.ndarray, top: float = 0.01) -> float:
    """Share of the slope's information, sum v(l - lbar_v)^2, carried by the top 1% of |l - lbar_v|."""
    lg = to_logit(p)
    v = p * (1.0 - p)
    lbar = float((v * lg).sum() / v.sum())
    contrib = v * (lg - lbar) ** 2
    k = max(1, int(np.ceil(top * len(lg))))
    idx = np.argsort(-np.abs(lg - lbar))[:k]
    return float(contrib[idx].sum() / contrib.sum())


def hospital_loo(df: pd.DataFrame, effect: str = "diff_RF_GB", var: str = "diff_var",
                 thresh: float = 3.0) -> pd.DataFrame:
    """Leave-one-hospital-out pooled effect and studentized deleted residual (flag only)."""
    d = df[np.isfinite(df[effect]) & np.isfinite(df[var]) & (df[var] > 0)].reset_index(drop=True)
    rows = []
    for i in range(len(d)):
        rest = d.drop(index=i)
        m = random_effects(rest[effect], rest[var])
        se = (m.ci_high - m.mu) / stats.t.ppf(0.975, m.k - 1)
        r = (d.loc[i, effect] - m.mu) / np.sqrt(d.loc[i, var] + m.tau2 + se ** 2)
        rows.append({"hospitalid": d.loc[i, "hospitalid"], "effect": d.loc[i, effect],
                     "mu_loo": m.mu, "tau2_loo": m.tau2, "resid": float(r),
                     "flag": bool(abs(r) > thresh)})
    return pd.DataFrame(rows)


def shared_resample_t2(
    fits: Sequence[FitPreds], common: Mapping[str, SetData],
    stat: Callable[[np.ndarray, np.ndarray], float], a: str, b: str, era: str,
    n_rep: int, seed: int, estimand: str = "A",
) -> tuple[np.ndarray, float]:
    """T2 replicates with one patient resample per set shared by all fits, fit resampling on top.

    Estimand D also resamples the internal test set (the same set for every fit). Returns the
    replicates and the point mean of the per-fit contrasts.
    """
    sets = [(era, 1.0)] + ([("internal_test", -1.0)] if estimand == "D" else [])
    samplers = {s: GroupResampler(common[s].groups) for s, _ in sets}
    rng = np.random.default_rng(seed)
    n = len(fits)

    def contrast(f: FitPreds, s: str, idx: np.ndarray) -> float:
        yy = common[s].y[idx]
        return stat(yy, f.preds[a][s][idx]) - stat(yy, f.preds[b][s][idx])

    vals = np.empty((n, n_rep))
    for r in range(n_rep):
        idx = {s: samplers[s].draw(rng) for s, _ in sets}
        for j, f in enumerate(fits):
            vals[j, r] = sum(sign * contrast(f, s, idx[s]) for s, sign in sets)
    pick = rng.integers(0, n, (n_rep, n))
    reps = vals[pick, np.arange(n_rep)[:, None]].mean(axis=1)
    full = {s: np.arange(len(common[s].y)) for s, _ in sets}
    ref = float(np.mean([sum(sign * contrast(f, s, full[s]) for s, sign in sets) for f in fits]))
    return reps, ref
