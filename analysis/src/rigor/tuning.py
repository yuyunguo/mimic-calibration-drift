"""Hyperparameter selection by validation log-loss (pre-registration Sections 5.1, 6.3).

Calibration slope is never a selection criterion. For boosted models the number of rounds is
chosen jointly with the configuration from the mean staged validation log-loss curve.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .config import model_grids
from .metrics import EPS
from .pipelines import make_estimator
from .stable import is_stable_grid, tune_stable

logger = logging.getLogger(__name__)

BOOSTED = ("GB", "XGB")
FIXED_ROUNDS_ARCHS = BOOSTED  # boosted rounds can be fixed explicitly via n_estimators


@dataclass(frozen=True)
class Tuned:
    """Selected configuration for one architecture."""

    arch: str
    params: dict[str, Any]
    rounds: Optional[int]
    cv_logloss: float
    table: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def final_params(self) -> dict[str, Any]:
        """Parameters for the final refit (boosted models get the selected number of rounds)."""
        return {**self.params, **({"n_estimators": self.rounds} if self.rounds else {})}


def _row_logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _staged_curve(model: Any, arch: str, Xv: np.ndarray, yv: np.ndarray) -> np.ndarray:
    """Validation log-loss after each boosting round (length ``GB_MAX_ROUNDS``)."""
    clf = model.named_steps["clf"]
    if arch == "GB":
        return np.array([_row_logloss(yv, p[:, 1]) for p in clf.staged_predict_proba(Xv)])
    curve = np.array(clf.evals_result()["validation_0"]["logloss"])
    return curve


ROUND_RULES = ("min", "one_se")


def one_se_round(fold_curves: np.ndarray, row_se: Optional[float] = None) -> int:
    """One-standard-error early stopping (S15): the first round whose mean validation log-loss is
    within one SE of the minimum. ``fold_curves`` has one row per validation fold. With several
    folds the SE is the standard error of the fold losses at the minimizing round; with one fold
    the caller supplies ``row_se``, the per-observation standard error at that round. Returns a
    1-based round that never exceeds the argmin round."""
    mean = fold_curves.mean(axis=0)
    r_min = int(np.argmin(mean))
    if fold_curves.shape[0] > 1:
        se = float(fold_curves[:, r_min].std(ddof=1) / np.sqrt(fold_curves.shape[0]))
    elif row_se is not None:
        se = float(row_se)
    else:
        raise ValueError("one_se_round needs several folds or a per-observation SE")
    return int(np.flatnonzero(mean <= mean[r_min] + se)[0]) + 1


def _row_se_at_round(model: Any, arch: str, Xv: np.ndarray, yv: np.ndarray, rnd: int) -> float:
    """Per-observation standard error of the validation log-loss after ``rnd`` rounds (GB only)."""
    if arch != "GB":
        raise ValueError("single-split one_se rule is implemented for GB only")
    for i, p in enumerate(model.named_steps["clf"].staged_predict_proba(Xv), start=1):
        if i == rnd:
            q = np.clip(p[:, 1], EPS, 1.0 - EPS)
            rows = -(yv * np.log(q) + (1.0 - yv) * np.log(1.0 - q))
            return float(rows.std(ddof=1) / np.sqrt(len(rows)))
    raise ValueError(f"round {rnd} beyond the fitted rounds")


def _fit_boosted_model(arch: str, params: dict[str, Any], cols: Sequence[str], Xtr: pd.DataFrame,
                       ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray, seed: int
                       ) -> tuple[np.ndarray, Any, np.ndarray]:
    """Fit on one fold; return the validation curve, the fitted pipeline and transformed Xva."""
    model = make_estimator(arch, params, cols, seed)
    prep = model.named_steps["prep"].fit(Xtr)
    Xt, Xv = prep.transform(Xtr), prep.transform(Xva)
    clf = model.named_steps["clf"]
    if arch == "XGB":
        clf.fit(Xt, ytr, eval_set=[(Xv, yva)], verbose=False)
    else:
        clf.fit(Xt, ytr)
    return _staged_curve(model, arch, Xv, yva), model, Xv


def _fit_boosted(arch: str, params: dict[str, Any], cols: Sequence[str], Xtr: pd.DataFrame,
                 ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray, seed: int) -> np.ndarray:
    model = make_estimator(arch, params, cols, seed)
    prep = model.named_steps["prep"].fit(Xtr)
    Xt, Xv = prep.transform(Xtr), prep.transform(Xva)
    clf = model.named_steps["clf"]
    if arch == "XGB":
        clf.fit(Xt, ytr, eval_set=[(Xv, yva)], verbose=False)
    else:
        clf.fit(Xt, ytr)
    return _staged_curve(model, arch, Xv, yva)


def _fit_plain(arch: str, params: dict[str, Any], cols: Sequence[str], Xtr: pd.DataFrame,
               ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray, seed: int) -> float:
    model = make_estimator(arch, params, cols, seed).fit(Xtr, ytr)
    return _row_logloss(yva, model.predict_proba(Xva)[:, 1])


def tune(
    arch: str,
    X: pd.DataFrame,
    y: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    cols: Sequence[str],
    seed: int,
    grid: Optional[list[dict[str, Any]]] = None,
) -> Tuned:
    """Select the configuration with the lowest mean log-loss over ``folds``.

    ``folds`` are (train_positions, validation_positions) into ``X``/``y``. With a single fold this
    is the Layer-1 fixed-validation tuning; with several it is the Layer-2 inner CV.
    """
    grid = grid if grid is not None else model_grids()[arch]
    if is_stable_grid(grid):  # Addendum A3: dynamics-constrained selection
        return tune_stable(arch, X, y, folds, cols, seed, grid)
    if len(grid) == 1 and "n_estimators" in grid[0] and arch in FIXED_ROUNDS_ARCHS:
        # A single fully specified configuration (e.g. the v1 a-priori settings, S4): no search.
        fixed = {k: v for k, v in grid[0].items() if k != "n_estimators"}
        return Tuned(arch, fixed, int(grid[0]["n_estimators"]), float("nan"),
                     ({**{k: str(v) for k, v in fixed.items()}, "rounds": grid[0]["n_estimators"],
                       "cv_logloss": float("nan")},))
    table: list[dict[str, Any]] = []
    best: Optional[tuple[float, dict[str, Any], Optional[int]]] = None
    for spec in grid:
        rule = spec.get("_round_rule", "min")
        if rule not in ROUND_RULES:
            raise ValueError(f"unknown _round_rule {rule!r}; expected one of {ROUND_RULES}")
        params = {k: v for k, v in spec.items() if not k.startswith("_")}
        if arch in BOOSTED:
            fitted = [_fit_boosted_model(arch, params, cols, X.iloc[tr], y[tr], X.iloc[va],
                                         y[va], seed) for tr, va in folds]
            fold_curves = np.vstack([f[0] for f in fitted])
            curves = fold_curves.mean(axis=0)
            score = float(curves.min())
            if rule == "one_se":
                row_se = None
                if len(folds) == 1:
                    model, Xv = fitted[0][1], fitted[0][2]
                    row_se = _row_se_at_round(model, arch, Xv, y[folds[0][1]],
                                              int(np.argmin(curves)) + 1)
                rounds = one_se_round(fold_curves, row_se)
            else:
                rounds = int(np.argmin(curves)) + 1
        else:
            rounds = None
            score = float(np.mean(
                [_fit_plain(arch, params, cols, X.iloc[tr], y[tr], X.iloc[va], y[va], seed)
                 for tr, va in folds]))
        row = {**{k: str(v) for k, v in params.items()}, "rounds": rounds, "cv_logloss": score}
        if rule != "min":  # keep existing grid tables byte-identical for the default rule
            row["round_rule"] = rule
        table.append(row)
        if best is None or score < best[0]:
            best = (score, params, rounds)
    assert best is not None
    logger.info("%s selected %s rounds=%s logloss=%.5f", arch, best[1], best[2], best[0])
    return Tuned(arch, best[1], best[2], best[0], tuple(table))
