"""Diagnostics produce well-formed, internally consistent curves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.diagnostics import gb_stage_curves, learning_curves, lr_convergence, rf_growth
from rigor.splits import layer1_split
from rigor.task import Task
from rigor.tuning import Tuned


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    n = 1800
    df = pd.DataFrame({"subject_id": rng.integers(0, 1400, n), "age": rng.integers(18, 91, n),
                       "x1": rng.normal(size=n)})
    lp = -2.2 + 0.03 * (df["age"] - 60) + 0.9 * df["x1"]
    df["died"] = (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int)
    task = Task("syn", ("age", "x1"), "died", df, {})
    split = layer1_split(task.y_dev, task.groups_dev)
    tuned = {
        "GB": Tuned("GB", {"learning_rate": 0.2, "max_depth": 2, "subsample": 1.0}, 40, 0.0),
        "RF": Tuned("RF", {"max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"}, None, 0.0),
        "LR": Tuned("LR", {"C": 1.0}, None, 0.0),
    }
    return task, split, tuned


def test_gb_curves_mark_selected_round_and_train_beats_val(setup) -> None:
    task, split, tuned = setup
    c = gb_stage_curves(task, split, tuned["GB"], step=50)
    assert c.loc[c["selected"], "round"].eq(40).all()
    assert set(c["set"]) == {"train", "val"}
    last = c[c["round"] == c["round"].max()].set_index("set")
    assert last.loc["train", "log_loss"] < last.loc["val", "log_loss"]  # overfitting gap visible


def test_rf_oob_close_to_validation(setup) -> None:
    task, split, tuned = setup
    g = rf_growth(task, split, tuned["RF"])
    assert set(g["set"]) == {"train", "val", "oob"} and g["trees"].max() == 500
    end = g[g["trees"] == 500].set_index("set")
    assert abs(end.loc["oob", "log_loss"] - end.loc["val", "log_loss"]) < 0.05
    oob = g[g["set"] == "oob"].sort_values("trees")["log_loss"].to_numpy()
    assert abs(oob[-1] - oob[-3]) < 0.01  # the out-of-bag curve has plateaued by 300-500 trees


def test_lr_converges_and_objective_decreases(setup) -> None:
    task, split, tuned = setup
    r = lr_convergence(task, split, tuned["LR"])
    assert r["converged"] and r["n_iter"] >= 1
    traj = r["trajectory"]["objective"].to_numpy()
    assert traj[-1] <= traj[0] + 1e-9
    assert r["grad_max_abs"] < 2e-4  # scikit-learn stops at max|gradient| <= tol = 1e-4
    assert len(r["path"]) == 7


def test_learning_curves_shape(setup) -> None:
    task, split, tuned = setup
    lc = learning_curves(task, split, tuned, ("LR",), fractions=(0.3, 1.0))
    assert set(lc["metric"]) == {"log_loss", "auroc", "slope"}
    assert set(lc["side"]) == {"train", "heldout"}
    assert lc["n_train"].nunique() == 2
