"""eICU-specific helpers on synthetic multi-hospital data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rigor.eicu_extras import apache_benchmark, hospital_meta, hospital_slopes
from rigor.layer1 import run_layer1
from rigor.task import Task

GRIDS = {"RF": [{"n_estimators": 15, "max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"}],
         "LR": [{"C": 1.0}],
         "GB": [{"learning_rate": 0.2, "max_depth": 2, "subsample": 1.0}]}


def _frame(rng, n, year_shift, start):
    age = rng.integers(18, 91, n).astype(float)
    x1 = rng.normal(size=n)
    lp = -2.3 + 0.03 * (age - 60) + 0.8 * x1 + year_shift
    p = 1 / (1 + np.exp(-lp))
    return pd.DataFrame({"subject_id": start + np.arange(n), "hospitalid": rng.integers(0, 12, n),
                         "age": age, "x1": x1, "died": (rng.random(n) < p).astype(int),
                         "apache_iva": np.where(rng.random(n) < 0.5, np.clip(p + rng.normal(0, .03, n), 0.001, .99), np.nan)})


def test_apache_benchmark_uses_only_available_rows_and_reports_coverage() -> None:
    rng = np.random.default_rng(0)
    task = Task("e", ("age", "x1"), "died", _frame(rng, 6000, 0.0, 0), {"2015": _frame(rng, 4000, 0.1, 10**6)})
    l1 = run_layer1(task, seeds=(42,), grids=GRIDS)
    b = apache_benchmark(task, l1.split, l1)
    assert {"APACHE_IVa", "RF", "LR", "GB"} <= set(b["arch"])
    cov = b[b["arch"] == "APACHE_IVa"]["coverage"]
    assert ((cov > 0.4) & (cov < 0.6)).all()
    n_by = b[b["set"] == "2015"].groupby("arch")["n"].first()
    assert n_by.nunique() == 1  # every model scored on the same rows


def test_hospital_slopes_and_meta() -> None:
    rng = np.random.default_rng(1)
    task = Task("e", ("age", "x1"), "died", _frame(rng, 6000, 0.0, 0), {"2015": _frame(rng, 6000, 0.1, 10**6)})
    l1 = run_layer1(task, seeds=(42,), grids=GRIDS)
    hs = hospital_slopes(task, l1, ("RF", "LR", "GB"), min_n=100, min_deaths=10, n_boot=20)
    assert len(hs) >= 5 and {"slope_RF", "se_RF", "diff_RF_GB", "diff_var"} <= set(hs.columns)
    assert (hs["se_RF"] > 0).all() and (hs["diff_var"] >= 0).all()
    m = hospital_meta(hs, ("RF", "LR", "GB"))
    assert set(m["quantity"]) == {"slope_RF", "slope_LR", "slope_GB", "diff_RF_GB"}
    assert (m["pi_low"] <= m["ci_low"]).all() and (m["ci_high"] <= m["pi_high"]).all()
