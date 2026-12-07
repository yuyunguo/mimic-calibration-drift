"""Peer-review round 1 analyses (Addendum A2, items ii-v): fit-exclusion bounds, cohort
characteristics and missingness by era, and between-architecture risk differences by stratum.

All functions work on stored predictions or the cohort frame; nothing is refitted here.
"""

from __future__ import annotations

import logging
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .config import ANCHORS, BOOT, ERAS
from .evaluate import draw_table
from .influence import SEED, central, per_fit_draws, per_fit_values, t2_draws
from .influence_run import draw_eras, global_index
from .layer1 import SetData
from .layer2 import FitPreds
from .metrics import calibration_slope
from .task import Task

logger = logging.getLogger(__name__)

EPS = 1e-6
COUNTS = ("n_prior_adm", "charlson_prior")
CONTINUOUS = ("age", "hr_first", "sbp_first", "rr_first",
              "spo2_first", "creatinine_first", "wbc_first", "sofa_day1")
BINARY = ("gender_male", "is_emergency")


# ---- (ii) fit-exclusion sensitivity ------------------------------------------------------

def fit_exclusion_bounds(
    fits: Sequence[FitPreds], common: Mapping[str, SetData], featureset: str,
    exclude: Optional[tuple[int, int]] = (4, 3), n_boot: int = BOOT.per_fit,
) -> pd.DataFrame:
    """T1 and T2a slope bounds (95% and 90%) with all fits and with one outer fit omitted.

    Draws and seeds reproduce the A1.2 influence analysis, so the all-fit columns equal the
    stored ``influence_cells.csv`` values.
    """
    keep = np.array([(f.repeat, f.fold) != exclude for f in fits])
    if exclude is not None and keep.all():
        raise ValueError(f"fit r{exclude[0]}k{exclude[1]} not among the stored fits")
    draws = draw_table(fits, common, ("RF", "GB", "LR"), calibration_slope, n_boot,
                       eras=draw_eras("MIMIC"))
    rows = []
    for a, b in ANCHORS.pairs:
        for est in ("A", "D"):
            for era in ERAS.prospective:
                c = per_fit_values(fits, common, calibration_slope, a, b, era, est)
                d = per_fit_draws(draws, a, b, era, est)
                gi = global_index("MIMIC", featureset, "slope", f"{a}-{b}", est, era)
                row = {"featureset": featureset, "pair": f"{a}-{b}", "estimand": est, "era": era,
                       "excluded_fit": f"r{exclude[0]}k{exclude[1]}" if exclude else ""}
                masks = [("all", np.ones_like(keep))] + ([("excl", keep)] if exclude else [])
                for tag, mask in masks:
                    cc, dd = c[mask], d[mask]
                    e = dd - dd.mean(axis=1, keepdims=True)
                    t2 = t2_draws(cc, e, np.random.default_rng(SEED + gi))
                    row[f"mean_{tag}"] = float(cc.mean())
                    for lvl in (0.95, 0.90):
                        k = int(lvl * 100)
                        row[f"t1_lo{k}_{tag}"], row[f"t1_hi{k}_{tag}"] = central(dd.ravel(), lvl)
                        row[f"t2a_lo{k}_{tag}"], row[f"t2a_hi{k}_{tag}"] = central(t2, lvl)
                rows.append(row)
    return pd.DataFrame(rows)


# ---- (iv) cohort characteristics and missingness ------------------------------------------

def _era_frames(task: Task) -> dict[str, pd.DataFrame]:
    return {ERAS.train: task.dev, **task.eras}


def cohort_characteristics(task: Task) -> pd.DataFrame:
    """Median (IQR) for continuous and n (%) for binary predictors, by era, before imputation."""
    rows = []
    for era, df in _era_frames(task).items():
        y = df[task.y_col].to_numpy()
        rows.append({"era": era, "variable": "admissions", "value": f"{len(df):,}"})
        rows.append({"era": era, "variable": "deaths", "value": f"{int(y.sum()):,} ({100 * y.mean():.1f}%)"})
        for col in BINARY:
            if col in task.cols:
                v = df[col].dropna()
                rows.append({"era": era, "variable": col,
                             "value": f"{int(v.sum()):,} ({100 * v.mean():.1f}%)"})
        for col in COUNTS:
            if col in task.cols:
                v = df[col].dropna()
                rows.append({"era": era, "variable": f"{col} >= 1",
                             "value": f"{int((v >= 1).sum()):,} ({100 * (v >= 1).mean():.1f}%)"})
                rows.append({"era": era, "variable": f"{col} mean", "value": f"{v.mean():.2f}"})
        for col in CONTINUOUS:
            if col in task.cols:
                q = df[col].dropna().quantile([0.25, 0.5, 0.75]).to_numpy()
                rows.append({"era": era, "variable": col,
                             "value": f"{q[1]:.1f} ({q[0]:.1f}–{q[2]:.1f})"})
    return pd.DataFrame(rows).pivot(index="variable", columns="era", values="value")


def missingness(task: Task) -> pd.DataFrame:
    """Percentage of rows with a missing value for each predictor, by era (before imputation)."""
    out = {era: {c: 100.0 * df[c].isna().mean() for c in task.cols}
           for era, df in _era_frames(task).items()}
    return pd.DataFrame(out).round(2)


# ---- (v) risk-stratum differences -----------------------------------------------------------

def _deciles(m: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.quantile(m, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(edges, m, side="right")


def top_stratum_displacement(p: np.ndarray, top: np.ndarray, delta: float) -> float:
    """Mean |expit(l + delta (l - mean_all l)) - expit(l)| over the ``top`` rows, centering at the
    mean logit of the whole era (as in Addendum A1 item i), maximized over the sign of delta."""
    lg = logit(np.clip(p, EPS, 1 - EPS))
    centered = lg - lg.mean()
    return max(float(np.mean(np.abs(expit(lg + s * delta * centered) - expit(lg))[top]))
               for s in (1.0, -1.0))


def risk_strata(
    fits: Sequence[FitPreds], common: Mapping[str, SetData], featureset: str,
    pairs: Sequence[tuple[str, str]] = (("RF", "GB"), ("RF", "LR")),
    eras: Sequence[str] = ERAS.prospective, n_bins: int = 10,
) -> pd.DataFrame:
    """Per decile of the pair-mean predicted risk: between-architecture differences and
    predicted versus observed mortality, mean over fits with 2.5th-97.5th fit percentiles."""
    rows = []
    for a, b in pairs:
        for era in eras:
            y = common[era].y
            per_fit = []
            for f in fits:
                pa, pb = f.preds[a][era], f.preds[b][era]
                dec = _deciles((pa + pb) / 2, n_bins)
                for k in range(n_bins):
                    s = dec == k
                    per_fit.append({"decile": k + 1, "abs_diff": np.mean(np.abs(pa[s] - pb[s])),
                                    "signed_diff": np.mean(pa[s] - pb[s]), f"pred_{a}": pa[s].mean(),
                                    f"pred_{b}": pb[s].mean(), "observed": y[s].mean(),
                                    "p90_abs_diff": np.quantile(np.abs(pa[s] - pb[s]), 0.9)})
            df = pd.DataFrame(per_fit)
            g = df.groupby("decile")
            summ = g.mean()
            for col in ("abs_diff", "signed_diff"):
                summ[f"{col}_q025"] = g[col].quantile(0.025)
                summ[f"{col}_q975"] = g[col].quantile(0.975)
            summ = summ.reset_index()
            summ.insert(0, "era", era)
            summ.insert(0, "pair", f"{a}-{b}")
            summ.insert(0, "featureset", featureset)
            rows.append(summ)
    return pd.concat(rows, ignore_index=True)


def bound_displacement_by_stratum(
    fits: Sequence[FitPreds], featureset: str, bounds: Mapping[tuple[str, str], float],
    pair: tuple[str, str] = ("RF", "GB"), n_bins: int = 10,
) -> pd.DataFrame:
    """Risk displacement implied by each slope bound, overall and in the top decile.

    ``bounds`` maps (era, estimator) to the bound magnitude; values are averaged over fits and
    maximized over the two architectures of the pair, as in the A1 risk-scale conversion.
    """
    a, b = pair
    rows = []
    for (era, estimator), delta in bounds.items():
        overall, top_vals = [], []
        for f in fits:
            pa, pb = f.preds[a][era], f.preds[b][era]
            top = _deciles((pa + pb) / 2, n_bins) == n_bins - 1
            allrows = np.ones_like(top)
            overall.append(max(top_stratum_displacement(p, allrows, delta) for p in (pa, pb)))
            top_vals.append(max(top_stratum_displacement(p, top, delta) for p in (pa, pb)))
        rows.append({"featureset": featureset, "pair": f"{a}-{b}", "era": era,
                     "estimator": estimator, "slope_bound": delta,
                     "displacement_all": float(np.mean(overall)),
                     "displacement_top_decile": float(np.mean(top_vals))})
    return pd.DataFrame(rows)


def bounds_from_influence(cells: pd.DataFrame, featureset: str, pair: str = "RF-GB",
                          level: int = 95) -> dict[tuple[str, str], float]:
    """Slope-bound magnitudes (interval limit furthest from zero) for estimand A, T1 and T2a at
    ``level`` (95 as registered in A2; 90 matches the A1 risk-scale conversion in the text)."""
    sub = cells[(cells.database == "MIMIC") & (cells.featureset == featureset)
                & (cells.metric == "slope") & (cells.pair == pair) & (cells.estimand == "A")]
    out: dict[tuple[str, str], float] = {}
    for r in sub.itertuples():
        out[(r.era, f"T1_{level}")] = max(abs(getattr(r, f"t1_lo_{level}")),
                                          abs(getattr(r, f"t1_hi_{level}")))
        out[(r.era, f"T2a_{level}")] = max(abs(getattr(r, f"t2a_lo_{level}")),
                                           abs(getattr(r, f"t2a_hi_{level}")))
    return out


def threshold_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """Sensitivity, specificity and balanced accuracy at ``threshold`` (predict death if p >= t)."""
    pred = p >= threshold
    pos, neg = y == 1, y == 0
    sens = float(pred[pos].mean()) if pos.any() else float("nan")
    spec = float((~pred[neg]).mean()) if neg.any() else float("nan")
    return {"sensitivity": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2}


def base_rate_accuracy(y: np.ndarray) -> float:
    """Accuracy of predicting survival for everyone."""
    return float(1.0 - np.mean(y))


__all__ = [
    "base_rate_accuracy", "bound_displacement_by_stratum", "bounds_from_influence",
    "cohort_characteristics", "fit_exclusion_bounds", "missingness", "risk_strata",
    "threshold_metrics", "top_stratum_displacement",
]
