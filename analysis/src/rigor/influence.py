"""Fit-level influence for the architecture contrasts (Addendum A1.2, protocol Section 3 L5).

The unit is the outer fit. T1 is the pre-registered pooled-draw interval; T2a resamples the
25 fit contrasts and adds one centered test-sampling draw (shared test noise is not averaged
down); T2b resamples the repeats as blocks. Nothing is excluded: flags and leave-one-out only
describe sensitivity.
"""

from __future__ import annotations

import logging
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import trim_mean

from .layer1 import SetData
from .layer2 import FitPreds

logger = logging.getLogger(__name__)

FLAG_Z = 3.5
TRIM = 0.2
N_REP = 10_000
SEED = 20261023
LEVELS = (0.95, 0.90)


def modified_z(values: np.ndarray) -> np.ndarray:
    """Iglewicz-Hoaglin modified z; all zeros when the MAD is zero (nothing is flagged)."""
    v = np.asarray(values, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad == 0:
        return np.zeros_like(v)
    return 0.6745 * (v - med) / mad


def flag_fits(values: np.ndarray, thresh: float = FLAG_Z) -> np.ndarray:
    return np.abs(modified_z(values)) > thresh


def per_fit_values(
    fits: Sequence[FitPreds], common: Mapping[str, SetData],
    stat: Callable[[np.ndarray, np.ndarray], float], a: str, b: str, era: str, estimand: str,
) -> np.ndarray:
    """Point contrast c_j of each fit: A = stat_a - stat_b on the era; D subtracts internal test."""
    y, yi = common[era].y, common["internal_test"].y
    out = np.empty(len(fits))
    for j, f in enumerate(fits):
        v = stat(y, f.preds[a][era]) - stat(y, f.preds[b][era])
        if estimand == "D":
            v -= stat(yi, f.preds[a]["internal_test"]) - stat(yi, f.preds[b]["internal_test"])
        out[j] = v
    return out


def per_fit_draws(
    draws: Mapping[tuple[str, str], np.ndarray], a: str, b: str, era: str, estimand: str,
) -> np.ndarray:
    """Per-fit paired bootstrap draws (n_fits, n_boot) of the contrast, as in ``contrast_draws``."""
    d = draws[(era, a)] - draws[(era, b)]
    if estimand == "D":
        d = d - (draws["internal_test", a] - draws["internal_test", b])
    return d


def t2_draws(
    c: np.ndarray, e: np.ndarray, rng: np.random.Generator, n_rep: int = N_REP,
    blocks: Optional[np.ndarray] = None, location: str = "mean",
) -> np.ndarray:
    """Two-stage T2 replicates: location of resampled fit contrasts + one random centered draw.

    ``blocks`` (equal-sized groups of fits, e.g. the repeats) are resampled instead of fits (T2b).
    ``location`` is mean, median, or trimmed (20%).
    """
    n, nb = e.shape
    if blocks is None:
        samp = c[rng.integers(0, n, (n_rep, n))]
    else:
        ids = np.unique(blocks)
        grid = np.stack([c[blocks == i] for i in ids])        # (n_blocks, block_size)
        pick = rng.integers(0, len(ids), (n_rep, len(ids)))
        samp = grid[pick].reshape(n_rep, -1)
    if location == "mean":
        loc = samp.mean(axis=1)
    elif location == "median":
        loc = np.median(samp, axis=1)
    else:
        loc = np.asarray(trim_mean(samp, TRIM, axis=1))
    noise = e[rng.integers(0, n, n_rep), rng.integers(0, nb, n_rep)]
    return loc + noise


def decompose(draws: np.ndarray) -> dict[str, float]:
    """Between-fit variance of the fit means, mean within-fit bootstrap variance, ICC, T2 variance."""
    n = draws.shape[0]
    between = float(np.var(draws.mean(axis=1), ddof=1))
    within = float(np.mean(np.var(draws, axis=1, ddof=1)))
    return {"between": between, "within": within, "icc": between / (between + within),
            "var_t2": between / n + within}


def central(d: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(d[np.isfinite(d)], [tail, 1.0 - tail])
    return float(lo), float(hi)


def _intervals(prefix: str, d: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for lv in LEVELS:
        lo, hi = central(d, lv)
        out[f"{prefix}_lo_{round(lv * 100)}"], out[f"{prefix}_hi_{round(lv * 100)}"] = lo, hi
    return out


def cell_summary(
    c: np.ndarray, draws: np.ndarray, blocks: np.ndarray, seed: int, n_rep: int = N_REP,
) -> dict[str, object]:
    """All L5 estimators for one contrast cell; ``c`` (n_fits,), ``draws`` (n_fits, n_boot)."""
    n = len(c)
    m = draws.mean(axis=1)
    e = draws - m[:, None]
    z = modified_z(c)
    flagged = [int(i) for i in np.flatnonzero(np.abs(z) > FLAG_Z)]
    rng = lambda: np.random.default_rng(seed)  # noqa: E731  (same stream for every estimator)
    out: dict[str, object] = {
        "n_fits": n, "mean": float(c.mean()), "median": float(np.median(c)),
        "trimmed": float(trim_mean(c, TRIM)), "n_flagged": len(flagged), "flagged_fits": flagged,
        "max_abs_z": float(np.abs(z).max()),
    }
    out.update(_intervals("t1", draws.ravel()))
    out.update(_intervals("t2a", t2_draws(c, e, rng(), n_rep)))
    out.update(_intervals("t2b", t2_draws(c, e, rng(), n_rep, blocks=blocks)))
    out.update(_intervals("med", t2_draws(c, e, rng(), n_rep, location="median")))
    out.update(_intervals("trim", t2_draws(c, e, rng(), n_rep, location="trimmed")))
    loo = []
    for j in range(n):
        keep = np.arange(n) != j
        d = t2_draws(c[keep], e[keep], rng(), n_rep)
        lo, hi = central(d, 0.95)
        t1lo, t1hi = central(draws[keep].ravel(), 0.95)
        lo90, hi90 = central(d, 0.90)
        t1lo90, t1hi90 = central(draws[keep].ravel(), 0.90)
        loo.append((float(c[keep].mean()), lo, hi, t1lo, t1hi, lo90, hi90, t1lo90, t1hi90))
    arr = np.array(loo)
    out["most_influential_fit"] = int(np.argmax(np.abs(arr[:, 0] - c.mean())))
    out["loo_mean_min"], out["loo_mean_max"] = float(arr[:, 0].min()), float(arr[:, 0].max())
    out["loo_lo_min"], out["loo_lo_max"] = float(arr[:, 1].min()), float(arr[:, 1].max())
    out["loo_hi_min"], out["loo_hi_max"] = float(arr[:, 2].min()), float(arr[:, 2].max())
    out["loo_t1_lo_min"], out["loo_t1_hi_max"] = float(arr[:, 3].min()), float(arr[:, 4].max())
    # 90% bounds, for equivalence claims (T2a: leave-one-out of the same replicates as above)
    for name, col in (("lo90", 5), ("hi90", 6), ("t1_lo90", 7), ("t1_hi90", 8)):
        out[f"loo_{name}_min"], out[f"loo_{name}_max"] = float(arr[:, col].min()), float(arr[:, col].max())
    out.update(decompose(draws))
    return out
