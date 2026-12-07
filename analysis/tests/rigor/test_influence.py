"""Fit-level influence (Addendum A1.2): flags, two-stage T2 bootstrap, leave-one-out, variance split."""

from __future__ import annotations

import numpy as np
import pytest

from rigor.influence import (
    cell_summary, decompose, flag_fits, modified_z, per_fit_values, t2_draws,
)
from rigor.layer2 import FitPreds
from rigor.layer1 import SetData
from rigor.metrics import calibration_slope

RNG = np.random.default_rng(1)


def test_modified_z_flags_planted_outlier_only() -> None:
    v = np.r_[RNG.normal(0, 0.02, 24), 0.36]
    flag = flag_fits(v)
    assert flag.tolist() == [False] * 24 + [True]


def test_mad_zero_flags_nothing() -> None:
    v = np.r_[np.zeros(20), 1.0, 2.0, 3.0, 4.0, 5.0]
    assert modified_z(v).tolist() == [0.0] * 25
    assert not flag_fits(v).any()


def test_t2_keeps_shared_test_noise_not_averaged_down() -> None:
    n, nb, sd = 25, 200, 0.05
    c = np.zeros(n)
    e = RNG.normal(0, sd, (n, nb))
    d = t2_draws(c, e, np.random.default_rng(2), 20_000)
    assert d.std() == pytest.approx(sd, rel=0.1)


def test_t2_between_fit_spread_shrinks_with_fit_count() -> None:
    n = 25
    c = RNG.normal(0, 0.1, n)
    d = t2_draws(c, np.zeros((n, 10)), np.random.default_rng(3), 20_000)
    assert d.std() == pytest.approx(c.std() / np.sqrt(n), rel=0.15)


def test_block_resampling_is_wider_than_fit_resampling() -> None:
    n = 25
    c = np.repeat(RNG.normal(0, 0.1, 5), 5) + RNG.normal(0, 0.005, n)
    e = np.zeros((n, 10))
    a = t2_draws(c, e, np.random.default_rng(4), 20_000)
    b = t2_draws(c, e, np.random.default_rng(4), 20_000, blocks=np.repeat(np.arange(5), 5))
    assert b.std() > 1.5 * a.std()


def test_decompose_icc() -> None:
    n, nb = 25, 400
    m = RNG.normal(0, 0.1, n)
    draws = m[:, None] + RNG.normal(0, 0.1, (n, nb))
    out = decompose(draws)
    assert out["icc"] == pytest.approx(0.5, abs=0.15)
    assert out["var_t2"] == pytest.approx(out["between"] / n + out["within"], rel=1e-9)


def test_cell_summary_loo_identifies_outlier_fit() -> None:
    n, nb = 25, 100
    c = RNG.normal(0.0, 0.01, n)
    c[7] = 0.5
    draws = c[:, None] + RNG.normal(0, 0.02, (n, nb))
    s = cell_summary(c, draws, blocks=np.repeat(np.arange(5), 5), seed=5, n_rep=4000)
    assert s["n_flagged"] == 1 and s["flagged_fits"] == [7]
    assert s["most_influential_fit"] == 7
    assert s["loo_hi_min"] < s["t2a_hi_95"] - 0.03
    assert s["t1_hi_95"] > s["t2a_hi_95"]
    assert s["median"] < s["mean"]


def test_per_fit_values_matches_manual_stat() -> None:
    rng = np.random.default_rng(6)
    n = 400
    y = (rng.random(n) < 0.3).astype(int)
    logit = rng.normal(-1, 1, n) + 1.5 * y

    def p(shift: float) -> np.ndarray:
        return 1 / (1 + np.exp(-(logit + shift)))

    fits = [FitPreds(0, k, {}, {"RF": {"E": p(0.0), "internal_test": p(0.0)},
                                "GB": {"E": p(0.3), "internal_test": p(0.3)}}, {}, {})
            for k in range(3)]
    common = {"E": SetData(y, np.arange(n)), "internal_test": SetData(y, np.arange(n))}
    a = per_fit_values(fits, common, calibration_slope, "RF", "GB", "E", "A")
    assert a[0] == pytest.approx(calibration_slope(y, p(0.0)) - calibration_slope(y, p(0.3)))
    d = per_fit_values(fits, common, calibration_slope, "RF", "GB", "E", "D")
    assert d[0] == pytest.approx(0.0, abs=1e-9)


def _loo_fixture() -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(11)
    n, nb = 25, 100
    c = r.normal(0.0, 0.01, n)
    c[7] = 0.5
    return c, c[:, None] + r.normal(0, 0.02, (n, nb))


def test_loo_90_bounds_are_nested_inside_the_95_bounds() -> None:
    c, draws = _loo_fixture()
    s = cell_summary(c, draws, blocks=np.repeat(np.arange(5), 5), seed=5, n_rep=4000)
    assert s["loo_hi90_max"] <= s["loo_hi_max"] and s["loo_lo90_min"] >= s["loo_lo_min"]
    assert s["loo_t1_hi90_max"] <= s["loo_t1_hi_max"] and s["loo_t1_lo90_min"] >= s["loo_t1_lo_min"]
    assert s["loo_hi90_min"] <= s["loo_hi90_max"] and s["loo_lo90_min"] <= s["loo_lo90_max"]


def test_loo_t1_90_bounds_match_a_direct_recomputation() -> None:
    c, draws = _loo_fixture()
    s = cell_summary(c, draws, blocks=np.repeat(np.arange(5), 5), seed=5, n_rep=4000)
    direct = [np.quantile(np.delete(draws, j, axis=0).ravel(), [0.05, 0.95]) for j in range(25)]
    assert s["loo_t1_hi90_max"] == pytest.approx(max(h for _, h in direct), abs=1e-12)
    assert s["loo_t1_lo90_min"] == pytest.approx(min(lo for lo, _ in direct), abs=1e-12)


def test_loo_95_outputs_are_unchanged_by_the_90_columns() -> None:
    c, draws = _loo_fixture()
    s = cell_summary(c, draws, blocks=np.repeat(np.arange(5), 5), seed=5, n_rep=4000)
    assert s["loo_lo_min"] == pytest.approx(-0.03964870742533636, abs=1e-12)
    assert s["loo_lo_max"] == pytest.approx(-0.03037331128645453, abs=1e-12)
    assert s["loo_hi_min"] == pytest.approx(0.038154805555151106, abs=1e-12)
    assert s["loo_hi_max"] == pytest.approx(0.08164688672218197, abs=1e-12)
    assert s["loo_t1_hi_max"] == pytest.approx(0.4887114132951596, abs=1e-12)
