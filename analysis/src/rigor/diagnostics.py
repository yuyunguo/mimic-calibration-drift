"""Training-process diagnostics (pre-registration Section 11; editor's concerns 3 and 4).

- GB: staged train/validation metrics per boosting round, with the selected round marked.
- RF: ensemble growth with out-of-bag and validation metrics against the number of trees.
- LR: lbfgs convergence (objective trajectory from fresh refits, final gradient norm, no warning)
  and the regularization path over C.
- All three: grouped learning curves against training-set size.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, roc_auc_score
from sklearn.model_selection import GroupKFold, learning_curve

from .config import GB_MAX_ROUNDS, SPLITS
from .metrics import EPS, calibration_slope, log_loss
from .pipelines import make_estimator
from .review_r1 import threshold_metrics
from .splits import DevSplit
from .task import Task
from .tuning import Tuned

logger = logging.getLogger(__name__)

RF_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500)


def _set_metrics(y: np.ndarray, p: np.ndarray, threshold: Optional[float] = None) -> dict[str, float]:
    p = np.clip(p, EPS, 1 - EPS)
    out = {"accuracy": float(np.mean((p >= 0.5) == y)), "log_loss": log_loss(y, p),
           "brier": float(np.mean((p - y) ** 2)), "auroc": float(roc_auc_score(y, p)),
           "slope": calibration_slope(y, p)}
    if threshold is not None:  # Addendum A2 (iii): threshold metrics at the training prevalence
        out.update(threshold_metrics(y, p, threshold))
    return out


def _prepared(task: Task, split: DevSplit, arch: str, params: dict[str, Any]) -> tuple:
    """Fit the preprocessing (+ scaling) on train only; return transformed train/val and y."""
    model = make_estimator(arch, params, task.cols, SPLITS.seed)
    train, val = task.dev.iloc[split.train], task.dev.iloc[split.val]
    ytr, yva = train[task.y_col].to_numpy().astype(int), val[task.y_col].to_numpy().astype(int)
    pre = model[:-1].fit(train, ytr)
    return model, pre.transform(train), ytr, pre.transform(val), yva


def gb_stage_curves(task: Task, split: DevSplit, tuned: Tuned, step: int = 5,
                    threshold: Optional[float] = None,
                    max_rounds: int = GB_MAX_ROUNDS) -> pd.DataFrame:
    """Per-round metrics for sklearn GB on train and validation (selected round included)."""
    params = {**tuned.params, "n_estimators": max_rounds}
    model, Xtr, ytr, Xva, yva = _prepared(task, split, "GB", params)
    clf = model.named_steps["clf"].fit(Xtr, ytr)
    keep = set(range(1, max_rounds + 1, step)) | {tuned.rounds or 1}
    rows = []
    for name, X, y in (("train", Xtr, ytr), ("val", Xva, yva)):
        for m, p in enumerate(clf.staged_predict_proba(X), start=1):
            if m in keep:
                rows.append({"set": name, "round": m, "selected": m == tuned.rounds,
                             **_set_metrics(y, p[:, 1], threshold)})
    return pd.DataFrame(rows)


def rf_growth(task: Task, split: DevSplit, tuned: Tuned,
              threshold: Optional[float] = None) -> pd.DataFrame:
    """Metrics against number of trees: train, validation, and out-of-bag."""
    n_trees = max(RF_GRID)
    params = {**tuned.params, "n_estimators": n_trees, "bootstrap": True}
    model, Xtr, ytr, Xva, yva = _prepared(task, split, "RF", params)
    clf = model.named_steps["clf"].fit(Xtr, ytr)
    tree_tr = [t.predict_proba(Xtr)[:, 1] for t in clf.estimators_]
    tree_va = [t.predict_proba(Xva)[:, 1] for t in clf.estimators_]
    oob_sum, oob_n = np.zeros(len(ytr)), np.zeros(len(ytr))
    rows = []
    for m, (ptr, pva, samples) in enumerate(zip(tree_tr, tree_va, clf.estimators_samples_), 1):
        mask = np.ones(len(ytr), bool)
        mask[samples] = False
        oob_sum[mask] += ptr[mask]
        oob_n[mask] += 1
        if m in RF_GRID:
            seen = oob_n > 0
            parts = {
                "train": (ytr, np.mean(tree_tr[:m], axis=0)),
                "val": (yva, np.mean(tree_va[:m], axis=0)),
                "oob": (ytr[seen], oob_sum[seen] / oob_n[seen]),
            }
            for name, (y, p) in parts.items():
                rows.append({"set": name, "trees": m, **_set_metrics(y, p, threshold)})
    return pd.DataFrame(rows)


def lr_convergence(task: Task, split: DevSplit, tuned: Tuned, max_probe: int = 60) -> dict[str, Any]:
    """Objective trajectory (fresh refits at max_iter = 1..n), final gradient norm, warnings."""
    model, Xtr, ytr, Xva, yva = _prepared(task, split, "LR", tuned.params)
    C = float(tuned.params["C"])
    clf = model.named_steps["clf"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf.fit(Xtr, ytr)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    n_iter = int(np.max(clf.n_iter_))

    def objective(w: np.ndarray, b: float) -> float:
        z = Xtr @ w + b
        ll = np.mean(np.logaddexp(0, z) - ytr * z)
        return float(C * len(ytr) * ll + 0.5 * w @ w)

    traj = []
    for k in range(1, min(n_iter, max_probe) + 1):
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            m.fit(Xtr, ytr)
        traj.append({"iteration": k, "objective": objective(m.coef_[0], float(m.intercept_[0]))})
    z = Xtr @ clf.coef_[0] + clf.intercept_[0]
    resid = 1.0 / (1.0 + np.exp(-z)) - ytr
    n = len(ytr)  # gradient of scikit-learn's normalised objective (its tol=1e-4 acts on max |g|)
    grad_w = (Xtr.T @ resid) / n + clf.coef_[0] / (C * n)
    grad_b = resid.sum() / n
    path = []
    for c in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0):
        m = LogisticRegression(C=c, solver="lbfgs", max_iter=5000).fit(Xtr, ytr)
        path.append({"C": c, "train_log_loss": log_loss(ytr, m.predict_proba(Xtr)[:, 1]),
                     "val_log_loss": log_loss(yva, m.predict_proba(Xva)[:, 1])})
    return {"converged": converged, "n_iter": n_iter,
            "grad_max_abs": float(np.max(np.abs(np.append(grad_w, grad_b)))),
            "trajectory": pd.DataFrame(traj), "path": pd.DataFrame(path)}


def learning_curves(
    task: Task, split: DevSplit, tuned: dict[str, Tuned], archs: Sequence[str],
    fractions: Sequence[float] = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0),
) -> pd.DataFrame:
    """Grouped 5-fold learning curves on train+validation rows (train vs held-out fold)."""
    tv = task.dev.iloc[split.train_val].reset_index(drop=True)
    y = tv[task.y_col].to_numpy().astype(int)
    groups = tv["subject_id"].to_numpy()
    scorers = {
        "log_loss": "neg_log_loss",
        "auroc": "roc_auc",
        "slope": make_scorer(calibration_slope, response_method="predict_proba"),
    }
    rows = []
    for arch in archs:
        est = make_estimator(arch, tuned[arch].final_params(), task.cols, SPLITS.seed)
        for metric, scorer in scorers.items():
            sizes, tr, te = learning_curve(
                est, tv[list(task.cols)], y, groups=groups, cv=GroupKFold(5),
                train_sizes=np.asarray(fractions), scoring=scorer, shuffle=True,
                random_state=SPLITS.seed, n_jobs=1)
            sign = -1.0 if metric == "log_loss" else 1.0
            for i, n in enumerate(sizes):
                for side, arr in (("train", tr), ("heldout", te)):
                    rows.append({"arch": arch, "metric": metric, "n_train": int(n), "side": side,
                                 "mean": sign * float(arr[i].mean()), "sd": float(arr[i].std())})
    return pd.DataFrame(rows)
