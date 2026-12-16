"""Addendum A3.2 (descriptive): capacity curves, prediction distribution, degradation under shift.

Nothing here tests a hypothesis; percentiles over fits describe fit-to-fit variation only.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .layer1 import SetData
from .layer2 import FitPreds
from .metrics import EPS, calibration_in_the_large, calibration_slope, log_loss, net_benefit
from .pipelines import make_estimator
from .review_r1 import threshold_metrics
from .splits import DevSplit
from .task import Task

logger = logging.getLogger(__name__)

CAP_GB_DEPTHS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8)
CAP_GB_PARAMS: dict[str, Any] = {"learning_rate": 0.02, "subsample": 0.8, "min_samples_leaf": 100}
CAP_GB_ROUNDS = 2000
CAP_RF_DEPTHS: tuple[Optional[int], ...] = (2, 3, 4, 6, 8, 12, None)
CAP_RF_LEAVES: tuple[int, ...] = (1, 5, 20, 100, 400)
NB_THRESHOLDS: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 11))
DEGRADATION_METRICS: tuple[str, ...] = ("auroc", "log_loss", "brier", "slope", "citl",
                                        "balanced_accuracy")


def set_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """Discrimination, overall, calibration and threshold metrics for one prediction vector."""
    q = np.clip(p, EPS, 1 - EPS)
    return {"auroc": float(roc_auc_score(y, q)), "log_loss": log_loss(y, q),
            "brier": float(np.mean((q - y) ** 2)), "slope": calibration_slope(y, q),
            "citl": calibration_in_the_large(y, q), "accuracy": float(np.mean((q >= 0.5) == y)),
            **threshold_metrics(y, q, threshold)}


# ---- (i) capacity curves -------------------------------------------------------------------

def _split_frames(task: Task, split: DevSplit) -> tuple:
    tr, va = task.dev.iloc[split.train], task.dev.iloc[split.val]
    return (tr, tr[task.y_col].to_numpy().astype(int), va, va[task.y_col].to_numpy().astype(int))


def capacity_curves(task: Task, split: DevSplit, seed: int) -> pd.DataFrame:
    """Training and validation metrics across GB depth (at the validation-minimizing round and at
    the last round) and across RF depth x minimum leaf size."""
    tr, ytr, va, yva = _split_frames(task, split)
    thr = float(ytr.mean())
    rows = []
    for d in CAP_GB_DEPTHS:
        params = {**CAP_GB_PARAMS, "max_depth": d, "n_estimators": CAP_GB_ROUNDS}
        model = make_estimator("GB", params, task.cols, seed)
        pre = model[:-1].fit(tr, ytr)
        Xt, Xv = pre.transform(tr), pre.transform(va)
        clf = model.named_steps["clf"].fit(Xt, ytr)
        val_curve = [log_loss(yva, p[:, 1]) for p in clf.staged_predict_proba(Xv)]
        best = int(np.argmin(val_curve)) + 1
        for label, rnd in (("val_min", best), ("last", CAP_GB_ROUNDS)):
            for name, X, y in (("train", Xt, ytr), ("val", Xv, yva)):
                p = next(pp for i, pp in enumerate(clf.staged_predict_proba(X), 1) if i == rnd)
                rows.append({"arch": "GB", "depth": d, "leaf": CAP_GB_PARAMS["min_samples_leaf"],
                             "rounds": rnd, "point": label, "set": name,
                             **set_metrics(y, p[:, 1], thr)})
        logger.info("capacity GB depth %s done", d)
    for d in CAP_RF_DEPTHS:
        for leaf in CAP_RF_LEAVES:
            params = {"n_estimators": 500, "max_depth": d, "min_samples_leaf": leaf,
                      "max_features": "sqrt"}
            model = make_estimator("RF", params, task.cols, seed, n_jobs=-1).fit(tr, ytr)
            for name, X, y in (("train", tr, ytr), ("val", va, yva)):
                rows.append({"arch": "RF", "depth": "none" if d is None else d, "leaf": leaf,
                             "rounds": None, "point": "final", "set": name,
                             **set_metrics(y, model.predict_proba(X)[:, 1], thr)})
        logger.info("capacity RF depth %s done", d)
    return pd.DataFrame(rows)


# ---- (ii) prediction distribution ------------------------------------------------------------

def _top_decile(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Observed event rate and mean predicted risk among the 10% highest predictions."""
    top = p >= np.quantile(p, 0.9)
    return float(np.mean(y[top])), float(np.mean(p[top]))


def prediction_share(fits: Sequence[FitPreds], common: Mapping[str, SetData], spec: str
                     ) -> pd.DataFrame:
    """Share of predictions >= 0.5 and upper quantiles of predicted risk, pooled over fits;
    observed and predicted risk in the top decile of each fit's own predictions, averaged
    over fits."""
    rows = []
    sets = ["heldout", *common]
    for arch in fits[0].preds:
        for s in sets:
            p = np.concatenate([f.preds[arch][s] for f in fits])
            top = [_top_decile(f.y["heldout"] if s == "heldout" else common[s].y, f.preds[arch][s])
                   for f in fits]
            rows.append({"spec": spec, "arch": arch, "set": s, "share_ge_0.5": float(np.mean(p >= 0.5)),
                         "p99": float(np.quantile(p, 0.99)), "max": float(p.max()),
                         "mean": float(p.mean()),
                         "top10_observed": float(np.mean([t[0] for t in top])),
                         "top10_predicted": float(np.mean([t[1] for t in top]))})
    return pd.DataFrame(rows)

def net_benefit_table(fits: Sequence[FitPreds], common: Mapping[str, SetData], spec: str,
                      thresholds: Sequence[float] = NB_THRESHOLDS) -> pd.DataFrame:
    """Decision-curve net benefit per fit, architecture, set and threshold (plan Section 7.1),
    with the treat-all and treat-none references for the same rows."""
    rows = []
    th = np.asarray(thresholds, dtype=float)
    for f in fits:
        ys = {"heldout": f.y["heldout"], **{n: s.y for n, s in common.items()}}
        for s, y in ys.items():
            prev = float(np.mean(y))
            treat_all = prev - (1.0 - prev) * th / (1.0 - th)
            for arch, by_set in f.preds.items():
                nb = net_benefit(y, by_set[s], th)
                rows += [{"spec": spec, "repeat": f.repeat, "fold": f.fold, "arch": arch, "set": s,
                          "threshold": float(t), "net_benefit": float(v), "treat_all": float(a)}
                         for t, v, a in zip(th, nb, treat_all)]
    return pd.DataFrame(rows)


# ---- (iii) degradation under shift -----------------------------------------------------------

def fit_set_metrics(fits: Sequence[FitPreds], common: Mapping[str, SetData], spec: str,
                    method: Optional[str] = None) -> pd.DataFrame:
    """Per fit, architecture and set (held-out and each common set), the metrics in
    :data:`DEGRADATION_METRICS`; threshold = training prevalence of the fit."""
    rows = []
    for f in fits:
        thr = float(np.mean(f.y["train"]))
        preds = f.preds if method is None else f.cal[method]
        ys = {"heldout": f.y["heldout"], **{n: s.y for n, s in common.items()}}
        for arch, by_set in preds.items():
            for s, y in ys.items():
                m = set_metrics(y, by_set[s], thr)
                rows.append({"spec": spec, "repeat": f.repeat, "fold": f.fold, "arch": arch,
                             "set": s, **{k: m[k] for k in DEGRADATION_METRICS}})
    return pd.DataFrame(rows)


def degradation(per_fit: pd.DataFrame, reference: str = "heldout") -> pd.DataFrame:
    """Per fit: metric(set) - metric(reference) for every non-reference set."""
    key = ["spec", "repeat", "fold", "arch"]
    mets = list(DEGRADATION_METRICS)
    ref = per_fit[per_fit["set"] == reference][key + mets]
    out = per_fit[per_fit["set"] != reference].merge(ref, on=key, suffixes=("", "_ref"),
                                                     validate="many_to_one")
    for m in mets:
        out[m] = out[m] - out[f"{m}_ref"]
    return out[key + ["set"] + mets].reset_index(drop=True)


def summarize(delta: pd.DataFrame) -> pd.DataFrame:
    """Mean and 2.5th-97.5th percentiles over fits of each change."""
    long = delta.melt(id_vars=["spec", "repeat", "fold", "arch", "set"],
                      value_vars=list(DEGRADATION_METRICS), var_name="metric", value_name="change")
    g = long.groupby(["spec", "arch", "set", "metric"])["change"]
    return g.agg(mean="mean", p2_5=lambda v: np.quantile(v, 0.025),
                 p97_5=lambda v: np.quantile(v, 0.975), n_fits="size").reset_index()


def paired_difference(delta: pd.DataFrame, spec: str, reference: str = "primary") -> pd.DataFrame:
    """Fit-paired difference in degradation, ``spec`` minus ``reference``."""
    key = ["repeat", "fold", "arch", "set"]
    a = delta[delta["spec"] == spec].set_index(key)[list(DEGRADATION_METRICS)]
    b = delta[delta["spec"] == reference].set_index(key)[list(DEGRADATION_METRICS)]
    d = (a - b).dropna(how="all").reset_index().assign(spec=f"{spec}-{reference}")
    return summarize(d)


__all__ = ["capacity_curves", "degradation", "fit_set_metrics", "paired_difference",
           "prediction_share", "set_metrics", "summarize"]
