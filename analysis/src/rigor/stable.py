"""Addendum A3 (peer-review round 2): dynamics-constrained retraining.

Configurations are admitted on their training behaviour before validation loss is compared:

- gap: mean inner-validation log-loss minus mean inner-training log-loss (at the selected round
  for boosted models) must not exceed ``A3.max_gap``;
- stability (boosted only): the mean validation curve must not rise more than ``A3.max_rise``
  above its minimum between the minimizing round and twice that round;
- among admissible configurations, those whose validation log-loss exceeds that of the best
  admissible one by no more than one paired standard error (per-row loss differences on the same
  validation rows) are kept and the one with the smallest gap is chosen.

If no configuration is admissible the smallest-gap configuration is chosen and the fallback is
recorded in its table row. Boosted rounds use a paired one-standard-error rule: the first round
whose pooled per-row validation loss exceeds that at the minimizing round by no more than one
paired standard error (amendment A3.1; the unpaired rule of S15 admitted the constant prediction).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .config import model_grids
from .metrics import EPS
from .pipelines import make_estimator

logger = logging.getLogger(__name__)

SELECT_KEY = "_select"
STABLE = "stable"


@dataclass(frozen=True)
class A3Spec:
    """Constants of Addendum A3, fixed at registration."""

    max_gap: float = 0.010
    max_rise: float = 0.002
    gb_max_rounds: int = 2000
    gb_learning_rates: tuple[float, ...] = (0.01, 0.02)
    gb_depths: tuple[int, ...] = (2, 3)
    gb_subsamples: tuple[float, ...] = (0.5, 0.8)
    gb_leaves: tuple[int, ...] = (100, 300)
    rf_depths: tuple[int, ...] = (3, 4, 5, 6, 8)
    rf_leaves: tuple[int, ...] = (200, 400, 800)
    rf_max_features: tuple[Any, ...] = ("sqrt", 0.5)
    rf_max_samples: float = 0.5


A3 = A3Spec()


def a3_grids() -> dict[str, list[dict[str, Any]]]:
    """A3 grids for RF, GB and LR (LR keeps the primary C grid); every entry selects by the
    dynamics-constrained rule."""
    rf = [{"n_estimators": 500, "max_depth": d, "min_samples_leaf": leaf, "max_features": mf,
           "max_samples": A3.rf_max_samples, SELECT_KEY: STABLE}
          for d in A3.rf_depths for leaf in A3.rf_leaves for mf in A3.rf_max_features]
    gb = [{"learning_rate": lr, "max_depth": d, "subsample": ss, "min_samples_leaf": leaf,
           "n_estimators": A3.gb_max_rounds, SELECT_KEY: STABLE}
          for lr in A3.gb_learning_rates for d in A3.gb_depths for ss in A3.gb_subsamples
          for leaf in A3.gb_leaves]
    lr = [{**c, SELECT_KEY: STABLE} for c in model_grids()["LR"]]
    return {"RF": rf, "GB": gb, "LR": lr}


def is_stable_grid(grid: Optional[Sequence[dict[str, Any]]]) -> bool:
    """True if every entry of ``grid`` asks for the A3 selection rule (mixing is refused)."""
    if not grid:
        return False
    flags = {g.get(SELECT_KEY) == STABLE for g in grid}
    if len(flags) > 1:
        raise ValueError("a grid must not mix the A3 selection rule with another rule")
    return flags.pop()


def _rows_logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.clip(p, EPS, 1.0 - EPS)
    return -(y * np.log(q) + (1.0 - y) * np.log(1.0 - q))


def curve_rise(mean_curve: np.ndarray) -> float:
    """Largest rise of ``mean_curve`` above its minimum from the minimizing round to twice it."""
    i = int(np.argmin(mean_curve))
    window = mean_curve[i: min(2 * (i + 1), len(mean_curve))]
    return float(window.max() - mean_curve[i])


def paired_excess(rows_a: np.ndarray, rows_b: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of the per-row loss difference ``rows_a - rows_b``."""
    d = np.asarray(rows_a, dtype=float) - np.asarray(rows_b, dtype=float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def _admissible(r: dict[str, Any], max_gap: float, max_rise: float) -> bool:
    return bool(r["gap"] <= max_gap and (np.isnan(r["rise"]) or r["rise"] <= max_rise))


def select_stable(rows: Sequence[dict[str, Any]], max_gap: float = A3.max_gap,
                  max_rise: float = A3.max_rise) -> tuple[int, bool]:
    """Index of the chosen row and whether it is admissible.

    Each row has ``val`` (pooled validation log-loss), ``losses`` (per-row validation losses on
    the shared validation rows), ``gap`` and ``rise`` (NaN for non-boosted models)."""
    if not rows:
        raise ValueError("no configurations to select from")
    ok = [i for i, r in enumerate(rows) if _admissible(r, max_gap, max_rise)]
    if not ok:
        return int(np.argmin([r["gap"] for r in rows])), False
    best = min(ok, key=lambda i: rows[i]["val"])
    near = []
    for i in ok:
        mean, se = paired_excess(rows[i]["losses"], rows[best]["losses"])
        if mean <= se:
            near.append(i)
    return min(near, key=lambda i: (rows[i]["gap"], rows[i]["val"])), True


def _boosted_fold(arch: str, params: dict[str, Any], cols: Sequence[str], Xtr: pd.DataFrame,
                  ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray, seed: int) -> tuple:
    """Fitted classifier with transformed train/validation matrices and the validation curve."""
    model = make_estimator(arch, params, cols, seed)
    prep = model.named_steps["prep"].fit(Xtr)
    Xt, Xv = prep.transform(Xtr), prep.transform(Xva)
    clf = model.named_steps["clf"].fit(Xt, ytr)
    curve = np.array([_rows_logloss(yva, p[:, 1]).mean() for p in clf.staged_predict_proba(Xv)])
    return clf, Xt, Xv, curve


def _staged_rows(clf: Any, X: np.ndarray, y: np.ndarray, rnd: int) -> np.ndarray:
    for i, p in enumerate(clf.staged_predict_proba(X), start=1):
        if i == rnd:
            return _rows_logloss(y, p[:, 1])
    raise ValueError(f"round {rnd} beyond the fitted rounds")


def paired_one_se_round(fitted: Sequence[tuple], y_vals: Sequence[np.ndarray], r_min: int) -> int:
    """First round whose pooled per-row validation loss exceeds that at ``r_min`` by no more than
    one paired standard error (amendment A3.1). ``fitted`` holds (clf, Xt, Xv, curve) per fold."""
    base = np.concatenate([_staged_rows(c, Xv, yv, r_min)
                           for (c, _, Xv, _), yv in zip(fitted, y_vals)])
    gens = [c.staged_predict_proba(Xv) for (c, _, Xv, _) in fitted]
    for r, probs in enumerate(zip(*gens), start=1):
        if r >= r_min:
            return r_min
        rows = np.concatenate([_rows_logloss(yv, p[:, 1]) for p, yv in zip(probs, y_vals)])
        mean, se = paired_excess(rows, base)
        if mean <= se:
            return r
    return r_min


def evaluate_config(arch: str, params: dict[str, Any], X: pd.DataFrame, y: np.ndarray,
                    folds: Sequence[tuple[np.ndarray, np.ndarray]], cols: Sequence[str],
                    seed: int) -> dict[str, Any]:
    """Pooled validation log-loss and per-row losses, the train-validation gap, curve rise and
    rounds. Per-row losses are concatenated in fold order, so rows align across configurations."""
    y_vals = [y[va] for _, va in folds]
    if arch == "GB":
        fitted = [_boosted_fold(arch, params, cols, X.iloc[tr], y[tr], X.iloc[va], y[va], seed)
                  for tr, va in folds]
        n = np.array([len(v) for v in y_vals], dtype=float)
        pooled = (np.vstack([f[3] for f in fitted]) * n[:, None]).sum(axis=0) / n.sum()
        r_min = int(np.argmin(pooled)) + 1
        rounds = paired_one_se_round(fitted, y_vals, r_min)
        val_rows = [_staged_rows(c, Xv, yv, rounds) for (c, _, Xv, _), yv in zip(fitted, y_vals)]
        tr_rows = [_staged_rows(c, Xt, y[tr], rounds) for (c, Xt, _, _), (tr, _)
                   in zip(fitted, folds)]
        rise = curve_rise(pooled)
    else:
        val_rows, tr_rows = [], []
        for tr, va in folds:
            m = make_estimator(arch, params, cols, seed).fit(X.iloc[tr], y[tr])
            val_rows.append(_rows_logloss(y[va], m.predict_proba(X.iloc[va])[:, 1]))
            tr_rows.append(_rows_logloss(y[tr], m.predict_proba(X.iloc[tr])[:, 1]))
        rounds, rise, r_min = None, float("nan"), None
    losses = np.concatenate(val_rows)
    val = float(losses.mean())
    gap = val - float(np.mean([r.mean() for r in tr_rows]))
    return {"val": val, "losses": losses, "gap": gap, "rise": rise, "rounds": rounds,
            "min_round": r_min}


def tune_stable(arch: str, X: pd.DataFrame, y: np.ndarray,
                folds: Sequence[tuple[np.ndarray, np.ndarray]], cols: Sequence[str], seed: int,
                grid: Sequence[dict[str, Any]]) -> Any:
    """A3 selection over ``grid``; returns a :class:`rigor.tuning.Tuned`."""
    from .tuning import Tuned  # local import: tuning dispatches to this module

    if arch not in ("GB", "RF", "LR"):
        raise ValueError(f"A3 selection is defined for GB, RF and LR, not {arch}")
    rows, params_list = [], []
    for spec in grid:
        params = {k: v for k, v in spec.items() if not k.startswith("_")}
        rows.append(evaluate_config(arch, params, X, y, folds, cols, seed))
        params_list.append(params)
    i, admissible = select_stable(rows)
    table = tuple({**{k: str(v) for k, v in p.items()}, "rounds": r["rounds"],
                   "cv_logloss": r["val"], "gap": r["gap"], "rise": r["rise"],
                   "min_round": r["min_round"], "chosen": j == i,
                   "admissible": _admissible(r, A3.max_gap, A3.max_rise),
                   "fallback": (j == i) and not admissible}
                  for j, (p, r) in enumerate(zip(params_list, rows)))
    params = params_list[i]
    if arch == "GB":
        params = {k: v for k, v in params.items() if k != "n_estimators"}
    logger.info("A3 %s selected %s rounds=%s val=%.5f gap=%.4f admissible=%s", arch, params,
                rows[i]["rounds"], rows[i]["val"], rows[i]["gap"], admissible)
    return Tuned(arch, params, rows[i]["rounds"], rows[i]["val"], table)
