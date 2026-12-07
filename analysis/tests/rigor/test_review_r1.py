"""Addendum A2 helpers: threshold metrics, strata, displacement, tables (synthetic data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.review_r1 import (
    _deciles, base_rate_accuracy, cohort_characteristics, missingness, threshold_metrics,
    top_stratum_displacement,
)
from rigor.task import Task


def test_threshold_metrics_known_values() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.05, 0.2, 0.01, 0.02, 0.03])
    m = threshold_metrics(y, p, threshold=0.1)
    assert m["sensitivity"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx(0.625)


def test_constant_prediction_has_balanced_accuracy_half() -> None:
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    m = threshold_metrics(y, np.full(10, 0.01), threshold=0.1)  # predicts survival for everyone
    assert m["balanced_accuracy"] == pytest.approx(0.5)
    assert base_rate_accuracy(y) == pytest.approx(0.9)


def test_deciles_are_balanced() -> None:
    m = np.random.default_rng(0).random(1000)
    counts = np.bincount(_deciles(m, 10), minlength=10)
    assert counts.min() >= 95 and counts.max() <= 105


def test_displacement_zero_at_zero_delta_and_larger_in_tails() -> None:
    rng = np.random.default_rng(1)
    p = 1 / (1 + np.exp(-rng.normal(-2.2, 1.0, 5000)))
    allrows = np.ones(5000, bool)
    assert top_stratum_displacement(p, allrows, 0.0) == pytest.approx(0.0)
    top = _deciles(p, 10) == 9
    assert top_stratum_displacement(p, top, 0.2) > top_stratum_displacement(p, allrows, 0.2)


def _task() -> Task:
    def df(n: int, miss: float, seed: int) -> pd.DataFrame:
        r = np.random.default_rng(seed)
        hr = r.normal(90, 15, n)
        hr[r.random(n) < miss] = np.nan
        return pd.DataFrame({"age": r.integers(18, 90, n).astype(float),
                             "gender_male": r.integers(0, 2, n), "hr_first": hr,
                             "y": r.integers(0, 2, n), "subject_id": np.arange(n)})
    return Task("t", ("age", "gender_male", "hr_first"), "y", df(200, 0.1, 0),
                {"2017 - 2019": df(100, 0.3, 1)})


def test_missingness_by_era() -> None:
    m = missingness(_task())
    assert m.loc["age"].eq(0).all()
    assert m.loc["hr_first", "2017 - 2019"] > m.loc["hr_first", "2014 - 2016"]


def test_characteristics_has_counts_per_era() -> None:
    c = cohort_characteristics(_task())
    assert c.loc["admissions", "2014 - 2016"] == "200"
    assert set(c.columns) == {"2014 - 2016", "2017 - 2019"}
