"""Addendum A3: dynamics-constrained selection admits on gap and stability before loss, and its
one-SE rules are paired (amendment A3.1)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from rigor.splits import inner_folds
from rigor.stable import (
    A3, a3_grids, curve_rise, is_stable_grid, paired_excess, select_stable,
)
from rigor.tuning import tune

NAN = float("nan")
BASE = np.random.default_rng(7).exponential(0.27, 2000)  # shared per-row validation losses


def _row(shift: float, gap: float, noise: float = 0.0, rise: float = NAN, seed: int = 0
         ) -> dict[str, object]:
    losses = BASE + shift + np.random.default_rng(seed).normal(0, noise, BASE.size)
    return {"val": float(losses.mean()), "losses": losses, "gap": gap, "rise": rise}


def test_paired_excess() -> None:
    m, se = paired_excess(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]))
    assert m == pytest.approx(1.0) and se == pytest.approx(1.0 / np.sqrt(3))


def test_inadmissible_lower_loss_loses_to_admissible() -> None:
    rows = [_row(0.000, 0.030), _row(0.010, 0.005)]
    assert select_stable(rows) == (1, True)


def test_within_paired_se_smallest_gap_wins() -> None:
    rows = [_row(0.0, 0.009), _row(0.0005, 0.002, noise=0.05, seed=1), _row(0.02, 0.000)]
    assert select_stable(rows) == (1, True)


def test_clear_paired_excess_is_not_chosen_for_its_gap() -> None:
    rows = [_row(0.0, 0.009), _row(0.005, 0.000, noise=0.01, seed=2)]
    assert select_stable(rows) == (0, True)


def test_rising_curve_is_inadmissible() -> None:
    rows = [_row(0.0, 0.001, rise=0.01), _row(0.01, 0.004, rise=0.0)]
    assert select_stable(rows) == (1, True)


def test_fallback_is_smallest_gap_and_flagged() -> None:
    rows = [_row(0.0, 0.05), _row(0.01, 0.02)]
    assert select_stable(rows) == (1, False)


def test_curve_rise_window_is_minimum_to_twice_minimum() -> None:
    c = np.array([5.0, 4.0, 3.0, 3.5, 3.1, 3.0, 9.0])  # min at round 3; window rounds 3..6
    assert curve_rise(c) == pytest.approx(0.5)


def test_grids_are_all_flagged_and_primary_grids_are_not() -> None:
    g = a3_grids()
    assert all(is_stable_grid(g[a]) for a in ("RF", "GB", "LR"))
    assert len(g["GB"]) == 16 and len(g["RF"]) == 30
    assert not is_stable_grid([{"C": 1.0}])
    with pytest.raises(ValueError):
        is_stable_grid([{"C": 1.0}, {"C": 2.0, "_select": "stable"}])


def _weak_signal(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Low-signal data like F1: about 10% events, AUROC near 0.67."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.integers(18, 91, n).astype(float),
                      "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    logit = -2.3 + 0.02 * (X["age"] - 60) + 0.35 * X["x1"]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y, rng.integers(0, int(n * 0.6), n)


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    return _weak_signal(1500, 3)


@pytest.mark.parametrize("arch", ["GB", "RF", "LR"])
def test_tune_dispatches_and_reports_gap(data, arch) -> None:
    X, y, g = data
    folds = inner_folds(y, g, seed=1, n_folds=3)
    grid = a3_grids()[arch][:2]
    if arch == "GB":
        grid = [{**c, "n_estimators": 300} for c in grid]
    t = tune(arch, X, y, folds, list(X.columns), 1, grid=grid)
    assert sum(r["chosen"] for r in t.table) == 1
    assert all(not k.startswith("_") for k in t.params)
    assert all(math.isfinite(r["gap"]) for r in t.table)
    if arch == "GB":
        assert "n_estimators" not in t.params and 1 <= t.rounds <= 300
        chosen = next(r for r in t.table if r["chosen"])
        assert t.rounds <= chosen["min_round"]
    else:
        assert t.rounds is None


def test_single_split_gb_does_not_select_the_constant_prediction() -> None:
    """Regression for amendment A3.1: with weak signal and a slow learning rate the unpaired
    per-observation SE admitted round 1; the paired rule must stop well after it."""
    X, y, _ = _weak_signal(6000, 11)
    idx = np.arange(len(y))
    folds = [(idx[:4500], idx[4500:])]
    grid = [{**a3_grids()["GB"][0], "n_estimators": 800}]  # learning rate 0.01
    t = tune("GB", X, y, folds, list(X.columns), 1, grid=grid)
    chosen = t.table[0]
    assert t.rounds > 0.3 * chosen["min_round"] and t.rounds > 50


def test_a3_constants_are_registered_values() -> None:
    assert (A3.max_gap, A3.max_rise, A3.gb_max_rounds) == (0.010, 0.002, 2000)
