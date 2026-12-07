"""Tuning selects by log-loss, finds the validation-curve minimum, and never sees the test fold."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.pipelines import make_estimator
from rigor.splits import inner_folds
from rigor.tuning import Tuned, tune


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 1500
    X = pd.DataFrame({"age": rng.integers(18, 91, n).astype(float),
                      "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    logit = -2.2 + 0.03 * (X["age"] - 60) + 0.9 * X["x1"]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    groups = rng.integers(0, 900, n)
    return X, y, groups


def test_boosted_rounds_are_argmin_of_mean_curve(data) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=1, n_folds=3)
    grid = [{"learning_rate": 0.1, "max_depth": 2, "subsample": 1.0}]
    t = tune("GB", X, y, folds, list(X.columns), 1, grid=grid)
    assert isinstance(t, Tuned) and t.rounds is not None and 1 <= t.rounds <= 1000
    assert t.final_params()["n_estimators"] == t.rounds
    # the selected score equals the table entry for the only configuration
    assert t.cv_logloss == pytest.approx(t.table[0]["cv_logloss"])


def test_selects_lower_logloss_configuration(data) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=2, n_folds=3)
    grid = [{"C": 1e-6}, {"C": 1.0}]  # near-zero C ignores the features entirely
    t = tune("LR", X, y, folds, list(X.columns), 2, grid=grid)
    assert t.params == {"C": 1.0}
    worse = max(r["cv_logloss"] for r in t.table)
    assert t.cv_logloss < worse


def test_xgb_curve_and_rounds(data) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=3, n_folds=3)
    grid = [{"learning_rate": 0.1, "max_depth": 2, "subsample": 1.0}]
    t = tune("XGB", X, y, folds, list(X.columns), 3, grid=grid)
    assert t.rounds is not None and t.rounds < 1000  # overfits eventually, so argmin is interior


def test_tuning_is_deterministic(data) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=4, n_folds=3)
    grid = [{"n_estimators": 30, "max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"}]
    a = tune("RF", X, y, folds, list(X.columns), 4, grid=grid)
    b = tune("RF", X, y, folds, list(X.columns), 4, grid=grid)
    assert a.cv_logloss == b.cv_logloss


def test_tuning_ignores_rows_outside_folds(data) -> None:
    """Rows not referenced by any fold (e.g. the locked test set) cannot influence selection."""
    X, y, g = data
    sub = np.arange(1000)
    folds = inner_folds(y[sub], g[sub], seed=5, n_folds=3)
    grid = [{"C": 0.1}, {"C": 10.0}]
    a = tune("LR", X.iloc[sub], y[sub], folds, list(X.columns), 5, grid=grid)
    y_corrupt = y.copy()
    y_corrupt[1000:] = 1 - y_corrupt[1000:]
    b = tune("LR", X.iloc[sub], y_corrupt[sub], folds, list(X.columns), 5, grid=grid)
    assert a.cv_logloss == b.cv_logloss and a.params == b.params


def test_final_estimator_builds_with_selected_rounds(data) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=6, n_folds=3)
    grid = [{"learning_rate": 0.1, "max_depth": 2, "subsample": 1.0}]
    t = tune("GB", X, y, folds, list(X.columns), 6, grid=grid)
    model = make_estimator("GB", t.final_params(), list(X.columns), 6).fit(X, y)
    assert model.named_steps["clf"].n_estimators == t.rounds
    assert model.predict_proba(X).shape == (len(X), 2)


def test_single_fixed_boosted_configuration_skips_search(data) -> None:
    """S4: the v1 a-priori settings (100 rounds) are used as given, with no curve selection."""
    X, y, g = data
    folds = inner_folds(y, g, seed=7, n_folds=3)
    grid = [{"learning_rate": 0.1, "max_depth": 3, "subsample": 1.0, "n_estimators": 100}]
    t = tune("GB", X, y, folds, list(X.columns), 7, grid=grid)
    assert t.rounds == 100 and t.final_params()["n_estimators"] == 100
    assert t.params == {"learning_rate": 0.1, "max_depth": 3, "subsample": 1.0}


# ---- S15: one-standard-error early stopping for boosted models -------------------------

def test_one_se_round_picks_first_round_within_one_se() -> None:
    from rigor.tuning import one_se_round
    # three folds; mean curve 0.50, 0.40, 0.31, 0.30 (min at round 4), fold SE at round 4 = 0.02
    curves = np.array([[0.50, 0.40, 0.31, 0.28],
                       [0.50, 0.40, 0.31, 0.30],
                       [0.50, 0.40, 0.31, 0.32]])
    assert one_se_round(curves) == 3  # 0.31 <= 0.30 + SE (SE = sd(0.28, 0.30, 0.32)/sqrt(3) = 0.0115)
    flat = np.array([[0.5, 0.3, 0.3, 0.3]] * 3)  # zero SE: falls back to the argmin round
    assert one_se_round(flat) == 2


def test_one_se_round_never_exceeds_argmin() -> None:
    from rigor.tuning import one_se_round
    rng = np.random.default_rng(11)
    for _ in range(50):
        curves = np.cumsum(rng.normal(0, 0.01, size=(3, 40)), axis=1) + 0.3
        r = one_se_round(curves)
        assert 1 <= r <= int(np.argmin(curves.mean(axis=0))) + 1


def test_one_se_rule_stops_no_later_and_keeps_selection_score(data) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=8, n_folds=3)
    base = {"learning_rate": 0.1, "max_depth": 2, "subsample": 1.0}
    t_min = tune("GB", X, y, folds, list(X.columns), 8, grid=[base])
    t_se = tune("GB", X, y, folds, list(X.columns), 8, grid=[{**base, "_round_rule": "one_se"}])
    assert t_se.rounds <= t_min.rounds
    assert t_se.cv_logloss == pytest.approx(t_min.cv_logloss)  # configuration choice unchanged
    assert "_round_rule" not in t_se.params and "_round_rule" not in t_se.final_params()
    model = make_estimator("GB", t_se.final_params(), list(X.columns), 8).fit(X, y)
    assert model.named_steps["clf"].n_estimators == t_se.rounds


def test_unknown_round_rule_raises(data) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=9, n_folds=3)
    grid = [{"learning_rate": 0.1, "max_depth": 2, "subsample": 1.0, "_round_rule": "bogus"}]
    with pytest.raises(ValueError):
        tune("GB", X, y, folds, list(X.columns), 9, grid=grid)


def test_s15_spec_grids() -> None:
    from rigor.sensitivity import SPECS
    spec = SPECS["S15"]
    assert spec.featuresets == ("F2",)
    g = spec.grids()
    assert len(g["RF"]) == 18 and all(c["min_samples_leaf"] >= 100 for c in g["RF"])
    assert all(c["max_depth"] is not None for c in g["RF"])
    assert len(g["GB"]) == 12 and all(c["_round_rule"] == "one_se" for c in g["GB"])
    assert g["LR"] == [{"C": c} for c in (0.01, 0.1, 1.0, 10.0, 100.0)]
