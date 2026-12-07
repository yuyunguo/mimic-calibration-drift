"""Random-effects meta-analysis and slope standard errors."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from rigor.meta import random_effects
from rigor.metrics import slope_with_se, to_logit


def test_reml_equal_variances_closed_form() -> None:
    y = np.array([0.9, 1.1, 1.3, 0.8, 1.0, 1.2, 0.7, 1.4])
    v = np.full(len(y), 0.01)
    r = random_effects(y, v)
    assert r.tau2 == pytest.approx(np.var(y, ddof=1) - 0.01, abs=1e-8)
    assert r.mu == pytest.approx(y.mean(), abs=1e-8)


def test_homogeneous_effects_give_zero_tau2_and_i2() -> None:
    rng = np.random.default_rng(0)
    v = np.full(60, 0.02)
    y = 1.0 + rng.normal(0, np.sqrt(v))
    r = random_effects(y, v)
    assert r.tau2 < 0.01 and r.i2 < 0.4
    assert r.ci_low < 1.0 < r.ci_high


def test_recovers_between_study_variance_and_prediction_interval_wider_than_ci() -> None:
    rng = np.random.default_rng(1)
    k = 400
    v = rng.uniform(0.005, 0.03, k)
    y = 1.0 + rng.normal(0, 0.2, k) + rng.normal(0, np.sqrt(v))
    r = random_effects(y, v)
    assert r.tau2 == pytest.approx(0.04, rel=0.2)
    assert (r.pi_high - r.pi_low) > 3 * (r.ci_high - r.ci_low)
    assert r.i2 > 0.5


def test_needs_three_studies() -> None:
    with pytest.raises(ValueError):
        random_effects([1.0, 1.1], [0.01, 0.01])


def test_slope_se_matches_statsmodels() -> None:
    rng = np.random.default_rng(2)
    p = rng.beta(1.5, 9, 5000)
    y = (rng.random(5000) < p).astype(int)
    b, se = slope_with_se(y, p)
    ref = sm.GLM(y, sm.add_constant(to_logit(p)), family=sm.families.Binomial()).fit()
    assert b == pytest.approx(ref.params[1], abs=1e-6)
    assert se == pytest.approx(ref.bse[1], rel=1e-4)
