"""Unit tests for metrics, splits, and bootstrap (leakage and correctness guards)."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from rigor.bootstrap import GroupResampler, holm, paired_draws, two_sided_p
from rigor.metrics import (
    calibration_in_the_large,
    calibration_slope,
    ece,
    flexible_calibration,
    to_logit,
)
from rigor.splits import assert_group_disjoint, layer1_split, outer_folds


@pytest.fixture(scope="module")
def synthetic() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    p_true = rng.beta(1.2, 8.0, size=20000)
    y = (rng.random(20000) < p_true).astype(int)
    return y, p_true


def test_slope_matches_statsmodels(synthetic: tuple[np.ndarray, np.ndarray]) -> None:
    y, p = synthetic
    lp = to_logit(p * 0.9 + 0.01)
    ref = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    mine = calibration_slope(y, 1 / (1 + np.exp(-lp)))
    assert mine == pytest.approx(ref.params[1], abs=1e-6)


def test_citl_uses_offset(synthetic: tuple[np.ndarray, np.ndarray]) -> None:
    y, p = synthetic
    p_shift = 1 / (1 + np.exp(-(to_logit(p) - 0.5)))
    ref = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(),
                 offset=to_logit(p_shift)).fit()
    assert calibration_in_the_large(y, p_shift) == pytest.approx(ref.params[0], abs=1e-6)
    assert calibration_in_the_large(y, p_shift) > 0.3  # underestimation is positive


def test_perfect_calibration_has_slope_one(synthetic: tuple[np.ndarray, np.ndarray]) -> None:
    y, p = synthetic
    assert calibration_slope(y, p) == pytest.approx(1.0, abs=0.08)
    assert abs(calibration_in_the_large(y, p)) < 0.08
    assert ece(y, p) < 0.01
    assert flexible_calibration(y, p)["ici"] < 0.01


def test_overdispersed_predictions_give_slope_below_one(
    synthetic: tuple[np.ndarray, np.ndarray],
) -> None:
    y, p = synthetic
    p_wide = 1 / (1 + np.exp(-1.5 * to_logit(p)))
    assert calibration_slope(y, p_wide) < 0.8


def test_layer1_split_is_patient_disjoint_and_stratified() -> None:
    rng = np.random.default_rng(1)
    groups = rng.integers(0, 3000, size=9000)
    y = (rng.random(9000) < 0.11).astype(int)
    s = layer1_split(y, groups)
    assert_group_disjoint(groups, s.train, s.val, s.test)
    assert len(np.unique(np.concatenate([s.train, s.val, s.test]))) == 9000
    assert abs(len(s.train) / 9000 - 0.70) < 0.04
    assert abs(len(s.val) / 9000 - 0.15) < 0.03
    for part in (s.train, s.val, s.test):
        assert abs(y[part].mean() - y.mean()) < 0.02


def test_outer_folds_patient_disjoint_and_count() -> None:
    rng = np.random.default_rng(2)
    groups = rng.integers(0, 2000, size=6000)
    y = (rng.random(6000) < 0.11).astype(int)
    folds = list(outer_folds(y, groups))
    assert len(folds) == 25
    for _, _, tr, te in folds:
        assert_group_disjoint(groups, tr, te)


def test_disjoint_check_detects_overlap() -> None:
    groups = np.array([1, 1, 2, 3])
    with pytest.raises(AssertionError):
        assert_group_disjoint(groups, np.array([0]), np.array([1]))


def test_group_resampler_keeps_whole_groups() -> None:
    groups = np.repeat(np.arange(50), np.arange(1, 51))
    rs = GroupResampler(groups)
    idx = rs.draw(np.random.default_rng(3))
    sampled_groups, counts = np.unique(groups[idx], return_counts=True)
    sizes = np.arange(1, 51)
    for g, c in zip(sampled_groups, counts):
        assert c % sizes[g] == 0  # a group enters in whole multiples of its size


def test_paired_draws_share_indices() -> None:
    rng = np.random.default_rng(4)
    y = (rng.random(500) < 0.2).astype(int)
    groups = np.arange(500)
    p = rng.random(500)
    out = paired_draws({"e": y}, {"e": {"a": p, "b": p}}, {"e": groups},
                       lambda yy, pp: float(pp.mean()), 50, np.random.default_rng(5))
    assert np.array_equal(out["e"]["a"], out["e"]["b"])


def test_holm_matches_hand_calculation() -> None:
    res = holm([0.01, 0.04, 0.03, 0.20], alpha=0.05)
    assert [round(r["p_holm"], 3) for r in res] == [0.04, 0.09, 0.09, 0.20]
    assert [r["reject"] for r in res] == [True, False, False, False]


def test_two_sided_p_floor() -> None:
    assert two_sided_p(np.ones(1000)) == pytest.approx(1 / 1000)
    assert two_sided_p(np.concatenate([np.ones(500), -np.ones(500)])) == pytest.approx(1.0)
