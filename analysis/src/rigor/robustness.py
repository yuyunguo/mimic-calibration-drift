"""Architecture-vs-configuration variance, mechanism measures, and shift decomposition (Section 8).

Section 8.4 follows deviation DV-1: label-shift logit correction cannot move the slope, so the shift
decomposition uses covariate reweighting of the internal test set for slope and CITL.
"""

from __future__ import annotations

import logging
from itertools import islice
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from .bootstrap import GroupResampler
from .config import BOOT, ERAS, GB_MAX_ROUNDS, SPLITS, model_grids
from .layer1 import evaluation_sets
from .metrics import calibration_in_the_large, calibration_slope, log_loss, to_logit
from .pipelines import make_estimator
from .splits import DevSplit
from .task import Task

logger = logging.getLogger(__name__)

SWEEP_ARCHS = ("RF", "LR", "GB")
PROSPECTIVE = ERAS.prospective


def _y(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy().astype(int)


def _gb_best_round(clf: GradientBoostingClassifier, Xv: np.ndarray, yv: np.ndarray) -> int:
    losses = [log_loss(yv, p[:, 1]) for p in clf.staged_predict_proba(Xv)]
    return int(np.argmin(losses)) + 1


def config_sweep(task: Task, split: DevSplit, archs: Sequence[str] = SWEEP_ARCHS) -> pd.DataFrame:
    """Fit every pre-registered grid configuration on the Layer-1 train split.

    Boosted models use the validation-optimal number of rounds. Records the internal-test slope,
    prospective-era slopes, drift (era - internal), validation log-loss, and RF tree variance.
    """
    sets = evaluation_sets(task, split)
    train = sets["train"]
    ytr, yva = _y(train, task.y_col), _y(sets["val"], task.y_col)
    rows: list[dict[str, Any]] = []
    for arch in archs:
        for params in model_grids()[arch]:
            p = {**params, **({"n_estimators": GB_MAX_ROUNDS} if arch == "GB" else {})}
            model = make_estimator(arch, p, task.cols, SPLITS.seed)
            pre = model[:-1].fit(train, ytr)
            clf = model.named_steps["clf"].fit(pre.transform(train), ytr)
            X = {n: pre.transform(d) for n, d in sets.items() if n != "train"}
            rounds: Optional[int] = None
            if arch == "GB":
                rounds = _gb_best_round(clf, X["val"], yva)
                pred = {n: next(islice(clf.staged_predict_proba(x), rounds - 1, rounds))[:, 1]
                        for n, x in X.items()}
            else:
                pred = {n: clf.predict_proba(x)[:, 1] for n, x in X.items()}
            ys = {n: _y(sets[n], task.y_col) for n in X}
            s_int = calibration_slope(ys["internal_test"], pred["internal_test"])
            row: dict[str, Any] = {
                "arch": arch, "config": str(params), "rounds": rounds,
                "val_log_loss": log_loss(yva, pred["val"]), "slope_internal": s_int,
                "logit_sd_internal": float(np.std(to_logit(pred["internal_test"]))),
            }
            for era in PROSPECTIVE:
                s = calibration_slope(ys[era], pred[era])
                row[f"slope_{era[:4]}"] = s
                row[f"drift_{era[:4]}"] = s - s_int
            if arch == "RF":
                tv = np.var([t.predict_proba(X["internal_test"])[:, 1] for t in clf.estimators_],
                            axis=0)
                row["tree_var_internal"] = float(tv.mean())
            rows.append(row)
        logger.info("sweep %s: %d configurations", arch, len(model_grids()[arch]))
    return pd.DataFrame(rows)


def variance_decomposition(sweep: pd.DataFrame) -> pd.DataFrame:
    """Share of across-configuration variance explained by architecture (eta^2), and range overlap."""
    out = []
    for col in [c for c in sweep.columns if c.startswith(("slope_", "drift_"))]:
        v = sweep[["arch", col]].dropna()
        grand = v[col].mean()
        ss_tot = float(((v[col] - grand) ** 2).sum())
        ss_between = float(sum(len(g) * (g[col].mean() - grand) ** 2 for _, g in v.groupby("arch")))
        ranges = {a: (g[col].min(), g[col].max()) for a, g in v.groupby("arch")}
        archs = sorted(ranges)
        overlap = any(ranges[a][0] <= ranges[b][1] and ranges[b][0] <= ranges[a][1]
                      for i, a in enumerate(archs) for b in archs[i + 1:])
        out.append({"outcome": col, "eta2": ss_between / ss_tot if ss_tot > 0 else np.nan,
                    "any_range_overlap": overlap,
                    **{f"{a}_min": ranges[a][0] for a in archs},
                    **{f"{a}_max": ranges[a][1] for a in archs}})
    return pd.DataFrame(out)


def mechanism_table(task: Task, split: DevSplit, rf_params: dict[str, Any],
                    gb_params: dict[str, Any], gb_rounds: int) -> pd.DataFrame:
    """Probability-compression measures per architecture and set (descriptive)."""
    sets = evaluation_sets(task, split)
    train = sets["train"]
    ytr = _y(train, task.y_col)
    prevalence = float(ytr.mean())
    rows: list[dict[str, Any]] = []

    rf = make_estimator("RF", rf_params, task.cols, SPLITS.seed)
    pre = rf[:-1].fit(train, ytr)
    rf_clf = rf.named_steps["clf"].fit(pre.transform(train), ytr)
    gb = make_estimator("GB", {**gb_params, "n_estimators": gb_rounds}, task.cols, SPLITS.seed)
    pre_g = gb[:-1].fit(train, ytr)
    gb_clf = gb.named_steps["clf"].fit(pre_g.transform(train), ytr)

    for name, df in sets.items():
        if name in ("train", "val"):
            continue
        Xr, Xg = pre.transform(df), pre_g.transform(df)
        tree_p = np.array([t.predict_proba(Xr)[:, 1] for t in rf_clf.estimators_])
        above = (tree_p > prevalence).mean(axis=0)
        rows.append({"arch": "RF", "set": name,
                     "logit_sd": float(np.std(to_logit(tree_p.mean(axis=0)))),
                     "tree_var_mean": float(tree_p.var(axis=0).mean()),
                     "vote_agreement": float(np.maximum(above, 1 - above).mean())})
        stages = np.array([np.ravel(st) for st in gb_clf.staged_decision_function(Xg)])
        f0 = to_logit(gb_clf.init_.predict_proba(Xg)[:, 1])
        contrib = np.diff(np.vstack([f0, stages]), axis=0)
        total = np.abs(stages[-1] - f0)
        k = max(1, int(np.ceil(0.1 * len(stages))))
        early = np.abs(stages[k - 1] - f0)
        rows.append({"arch": "GB", "set": name, "logit_sd": float(np.std(stages[-1])),
                     "abs_stage_contrib_mean": float(np.abs(contrib).sum(axis=0).mean()),
                     "early_share": float(np.mean(early[total > 1e-9] / total[total > 1e-9]))})
    return pd.DataFrame(rows)


def importance_weights(
    task: Task, split: DevSplit, era: str, clip: tuple[float, float] = (1, 99)
) -> tuple[np.ndarray, float]:
    """Weights for the internal-test rows toward the target era's covariate distribution (DV-1)."""
    sets = evaluation_sets(task, split)
    train, test, target = sets["train"], sets["internal_test"], sets[era]
    cols = list(task.cols)
    pre = make_estimator("LR", {"C": 1.0}, task.cols, SPLITS.seed)[:-2].fit(train, None)
    Xd = np.vstack([pre.transform(train), pre.transform(target)])
    yd = np.r_[np.zeros(len(train)), np.ones(len(target))]
    dom = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1,
                                     random_state=SPLITS.seed).fit(Xd, yd)
    p = dom.predict_proba(pre.transform(test[cols]))[:, 1].clip(1e-4, 1 - 1e-4)
    w = (p / (1 - p)) * (len(train) / len(target))
    lo, hi = np.percentile(w, clip)
    w = np.clip(w, lo, hi)
    ess = float(w.sum() ** 2 / (w ** 2).sum())
    return w, ess


def shift_decomposition(
    task: Task, split: DevSplit, preds: dict[str, dict[str, np.ndarray]],
    archs: Sequence[str] = SWEEP_ARCHS, n_boot: int = BOOT.layer1,
) -> pd.DataFrame:
    """Covariate-shift vs residual (concept) components of the slope and CITL change (DV-1)."""
    sets = evaluation_sets(task, split)
    y_int = _y(sets["internal_test"], task.y_col)
    g_int = sets["internal_test"]["subject_id"].to_numpy()
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(BOOT.seed)
    for era in PROSPECTIVE:
        w, ess = importance_weights(task, split, era)
        y_e, g_e = _y(sets[era], task.y_col), sets[era]["subject_id"].to_numpy()
        r_int, r_e = GroupResampler(g_int), GroupResampler(g_e)
        draws = {a: {k: np.empty(n_boot) for k in ("cov_slope", "res_slope", "cov_citl", "res_citl")}
                 for a in archs}
        for b in range(n_boot):
            i, e = r_int.draw(rng), r_e.draw(rng)
            for a in archs:
                p_i, p_e = preds[a]["internal_test"][i], preds[a][era][e]
                s_i = calibration_slope(y_int[i], p_i)
                s_w = calibration_slope(y_int[i], p_i, w[i])
                c_i = calibration_in_the_large(y_int[i], p_i)
                c_w = calibration_in_the_large(y_int[i], p_i, w[i])
                d = draws[a]
                d["cov_slope"][b], d["res_slope"][b] = s_w - s_i, calibration_slope(y_e[e], p_e) - s_w
                d["cov_citl"][b], d["res_citl"][b] = c_w - c_i, calibration_in_the_large(y_e[e], p_e) - c_w
        for a in archs:
            p_i, p_e = preds[a]["internal_test"], preds[a][era]
            s_i, c_i = calibration_slope(y_int, p_i), calibration_in_the_large(y_int, p_i)
            s_w, c_w = calibration_slope(y_int, p_i, w), calibration_in_the_large(y_int, p_i, w)
            s_e, c_e = calibration_slope(y_e, p_e), calibration_in_the_large(y_e, p_e)
            point = {"cov_slope": s_w - s_i, "res_slope": s_e - s_w,
                     "cov_citl": c_w - c_i, "res_citl": c_e - c_w}
            rows.append({
                "arch": a, "era": era, "ess": ess, "slope_internal": s_i, "slope_era": s_e,
                "citl_internal": c_i, "citl_era": c_e,
                **{k: v for k, v in point.items()},
                **{f"{k}_lo": float(np.quantile(draws[a][k], 0.025)) for k in point},
                **{f"{k}_hi": float(np.quantile(draws[a][k], 0.975)) for k in point},
            })
    return pd.DataFrame(rows)

