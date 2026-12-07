"""Robustness analyses on synthetic data with a known shift structure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.config import ERAS
from rigor.layer1 import evaluation_sets, fit_predict
from rigor.robustness import (
    config_sweep, importance_weights, mechanism_table, shift_decomposition, variance_decomposition,
)
from rigor.splits import layer1_split
from rigor.task import Task
from rigor.tuning import Tuned


def _rows(rng, n, covariate_shift=0.0, concept_shift=0.0, start=0):
    age = np.clip(rng.normal(62 + covariate_shift, 14, n), 18, 91)
    x1 = rng.normal(size=n)
    lp = -2.4 + 0.03 * (age - 62) + 0.8 * x1 + concept_shift
    return pd.DataFrame({"subject_id": start + rng.integers(0, int(n * 0.85), n), "age": age,
                         "x1": x1, "died": (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int)})


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    dev = _rows(rng, 3000)
    eras = {e: _rows(rng, 1200, covariate_shift=4.0 * (i >= 2), start=100000 * (i + 1))
            for i, e in enumerate(ERAS.tests)}
    task = Task("syn", ("age", "x1"), "died", dev, eras)
    return task, layer1_split(task.y_dev, task.groups_dev)


def test_variance_decomposition_eta2_bounds_and_overlap() -> None:
    sweep = pd.DataFrame({"arch": ["RF"] * 3 + ["GB"] * 3,
                          "drift_2017": [0.30, 0.31, 0.32, 0.10, 0.11, 0.12]})
    out = variance_decomposition(sweep).iloc[0]
    assert out["eta2"] > 0.95 and not out["any_range_overlap"]
    sweep["drift_2017"] = [0.1, 0.2, 0.3, 0.15, 0.25, 0.35]
    out = variance_decomposition(sweep).iloc[0]
    assert out["eta2"] < 0.2 and out["any_range_overlap"]


def test_importance_weights_up_weight_older_patients(setup) -> None:
    task, split = setup
    w, ess = importance_weights(task, split, "2020 - 2022")  # era with older covariates
    age = task.dev.iloc[split.test]["age"].to_numpy()
    assert np.corrcoef(w, age)[0, 1] > 0.2
    assert 1 < ess <= len(w)


def test_shift_decomposition_components_sum_to_total(setup) -> None:
    task, split = setup
    sets = evaluation_sets(task, split)
    t = Tuned("LR", {"C": 1.0}, None, 0.0)
    preds = {"LR": fit_predict("LR", t, task.cols, sets["train"], "died", 42, sets)}
    d = shift_decomposition(task, split, preds, archs=("LR",), n_boot=30)
    assert set(d["era"]) == set(ERAS.prospective)
    total = d["slope_era"] - d["slope_internal"]
    assert np.allclose(d["cov_slope"] + d["res_slope"], total)
    assert np.allclose(d["cov_citl"] + d["res_citl"], d["citl_era"] - d["citl_internal"])
    assert (d["cov_slope_lo"] <= d["cov_slope_hi"]).all()


def test_mechanism_table_columns(setup) -> None:
    task, split = setup
    m = mechanism_table(task, split, {"n_estimators": 60, "max_depth": 4, "min_samples_leaf": 20,
                                      "max_features": "sqrt"},
                        {"learning_rate": 0.1, "max_depth": 2, "subsample": 1.0}, 40)
    rf, gb = m[m["arch"] == "RF"], m[m["arch"] == "GB"]
    assert {"tree_var_mean", "vote_agreement"} <= set(rf.columns)
    assert {"abs_stage_contrib_mean", "early_share"} <= set(gb.columns)
    assert ((rf["vote_agreement"] >= 0.5) & (rf["vote_agreement"] <= 1)).all()
    assert ((gb["early_share"] > 0) & (gb["early_share"] <= 3)).all()


def test_config_sweep_small_grid(setup, monkeypatch) -> None:
    task, split = setup
    import rigor.robustness as rb
    monkeypatch.setattr(rb, "model_grids", lambda: {
        "RF": [{"n_estimators": 20, "max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"}],
        "LR": [{"C": 0.1}, {"C": 1.0}],
        "GB": [{"learning_rate": 0.2, "max_depth": 2, "subsample": 1.0}]})
    sw = config_sweep(task, split)
    assert len(sw) == 4 and {"drift_2017", "drift_2020", "tree_var_internal"} <= set(sw.columns)
    assert sw.loc[sw["arch"] == "GB", "rounds"].notna().all()
    assert np.allclose(sw["drift_2017"], sw["slope_2017"] - sw["slope_internal"])
