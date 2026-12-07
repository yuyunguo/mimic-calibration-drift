"""Calibration and discrimination metrics (pre-registration Section 7.1).

Calibration follows the Van Calster hierarchy:
- calibration-in-the-large (CITL): intercept with the predicted logit as an offset (slope fixed at 1);
- weak calibration: logistic recalibration slope;
- moderate calibration: flexible (loess) calibration curve summarised by ICI, E50, E90, and ECE.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from sklearn.metrics import roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

logger = logging.getLogger(__name__)

EPS = 1e-6


def to_logit(p: np.ndarray) -> np.ndarray:
    """Convert probabilities to log-odds with clipping."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def _irls(
    x: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray,
    fit_slope: bool,
    weights: Optional[np.ndarray],
    max_iter: int = 50,
    tol: float = 1e-10,
) -> tuple[float, float]:
    """Newton–Raphson for logit(P) = a + b*x + offset (b fixed at 0 when ``fit_slope`` is False)."""
    w = np.ones_like(y, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    a, b = 0.0, 0.0
    for _ in range(max_iter):
        eta = a + b * x + offset
        mu = 1.0 / (1.0 + np.exp(-eta))
        r = w * (y - mu)
        v = w * mu * (1.0 - mu)
        if fit_slope:
            g = np.array([r.sum(), (r * x).sum()])
            h = np.array([[v.sum(), (v * x).sum()], [(v * x).sum(), (v * x * x).sum()]])
            try:
                step = np.linalg.solve(h, g)
            except np.linalg.LinAlgError:
                logger.warning("Singular Hessian in logistic recalibration; returning NaN")
                return float("nan"), float("nan")
            a, b = a + step[0], b + step[1]
            if np.max(np.abs(step)) < tol:
                break
        else:
            step_a = r.sum() / max(v.sum(), 1e-300)
            a += step_a
            if abs(step_a) < tol:
                break
    return float(a), float(b)


def calibration_slope(
    y: np.ndarray, p: np.ndarray, weights: Optional[np.ndarray] = None
) -> float:
    """Weak calibration: slope of logistic recalibration on the predicted logit."""
    lp = to_logit(p)
    _, b = _irls(lp, np.asarray(y, dtype=float), np.zeros_like(lp), True, weights)
    return b


def slope_with_se(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Calibration slope and its model-based standard error (inverse observed information)."""
    lp = to_logit(p)
    y = np.asarray(y, dtype=float)
    a, b = _irls(lp, y, np.zeros_like(lp), True, None)
    mu = 1.0 / (1.0 + np.exp(-(a + b * lp)))
    v = mu * (1.0 - mu)
    info = np.array([[v.sum(), (v * lp).sum()], [(v * lp).sum(), (v * lp * lp).sum()]])
    try:
        cov = np.linalg.inv(info)
    except np.linalg.LinAlgError:
        return b, float("nan")
    return b, float(np.sqrt(cov[1, 1]))


def platt_fit(
    y: np.ndarray, p: np.ndarray, weights: Optional[np.ndarray] = None
) -> tuple[float, float]:
    """Platt scaling: (intercept, slope) of logit(P) = a + b * logit(p)."""
    lp = to_logit(p)
    return _irls(lp, np.asarray(y, dtype=float), np.zeros_like(lp), True, weights)


def calibration_in_the_large(
    y: np.ndarray, p: np.ndarray, weights: Optional[np.ndarray] = None
) -> float:
    """CITL: intercept of logit(P) = a + offset(logit p); 0 is ideal, > 0 means underestimation."""
    lp = to_logit(p)
    a, _ = _irls(np.zeros_like(lp), np.asarray(y, dtype=float), lp, False, weights)
    return a


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10, strategy: str = "uniform") -> float:
    """Expected calibration error with uniform or quantile bins."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
    else:
        raise ValueError(f"Unknown ECE strategy: {strategy}")
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    total = 0.0
    for b in np.unique(idx):
        m = idx == b
        total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def flexible_calibration(
    y: np.ndarray, p: np.ndarray, frac: float = 0.75
) -> dict[str, float]:
    """Loess calibration curve summaries: ICI (mean), E50 (median), E90 absolute error."""
    p = np.asarray(p, dtype=float)
    delta = 0.005 * float(np.ptp(p)) if np.ptp(p) > 0 else 0.0
    smoothed = lowess(np.asarray(y, dtype=float), p, frac=frac, it=0, delta=delta,
                      return_sorted=False)
    err = np.abs(np.clip(smoothed, 0.0, 1.0) - p)
    return {"ici": float(err.mean()), "e50": float(np.median(err)),
            "e90": float(np.quantile(err, 0.9))}


def net_benefit(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Decision-curve net benefit at each threshold probability."""
    y = np.asarray(y, dtype=int)
    n = len(y)
    out = np.empty(len(thresholds))
    for i, t in enumerate(thresholds):
        pos = p >= t
        tp = np.sum(pos & (y == 1))
        fp = np.sum(pos & (y == 0))
        out[i] = tp / n - fp / n * (t / (1.0 - t))
    return out


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fast_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Metrics cheap enough for every bootstrap draw."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    auroc = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    return {
        "slope": calibration_slope(y, p),
        "citl": calibration_in_the_large(y, p),
        "ece": ece(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "auroc": auroc,
    }


def full_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """All pre-registered point metrics for one cohort."""
    out = fast_metrics(y, p)
    out.update(flexible_calibration(y, p))
    out["ece_quantile"] = ece(y, p, strategy="quantile")
    out["log_loss"] = log_loss(y, p)
    out["accuracy"] = float(np.mean((np.asarray(p) >= 0.5) == np.asarray(y)))
    out["prevalence"] = float(np.mean(y))
    out["mean_pred"] = float(np.mean(p))
    out["logit_sd"] = float(np.std(to_logit(p)))
    out["n"] = int(len(y))
    return out
