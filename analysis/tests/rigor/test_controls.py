"""Controls for Addendum A1: refit-noise placebo, logit spike-in, and minimum detectable effect."""

from __future__ import annotations

import numpy as np

from rigor.config import ERAS
from rigor.controls import (minimum_detectable_effect, placebo_contrasts, spike_in_check,
                            spike_logit)
from rigor.layer1 import Layer1Result, SetData
from rigor.metrics import calibration_slope, platt_fit

RNG = np.random.default_rng(0)
NAMES = ("internal_test", *ERAS.prospective)


def _calibrated(n: int, sd: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    z = RNG.normal(-2.0, sd, n)
    p = 1 / (1 + np.exp(-z))
    return (RNG.random(n) < p).astype(int), p


def test_spike_shifts_slope_by_delta() -> None:
    y, p = _calibrated(200_000)
    assert 1.18 < calibration_slope(y, spike_logit(p, y, 0.2)) < 1.22


def test_spike_preserves_recalibration_intercept() -> None:
    y, p = _calibrated(200_000)
    a0, _ = platt_fit(y, p)
    a1, _ = platt_fit(y, spike_logit(p, y, 0.2))
    assert abs(a1 - a0) < 0.02


def test_spike_does_not_mutate_input() -> None:
    y, p = _calibrated(5_000)
    before = p.copy()
    spike_logit(p, y, 0.19)
    assert np.array_equal(p, before)


def test_mde_matches_analytic() -> None:
    assert abs(minimum_detectable_effect(RNG.normal(0.0, 0.1, 200_000)) - 0.358) < 0.02


def _layer1(n: int = 6000, seeds: tuple[int, ...] = (42, 43, 44, 45, 46)) -> Layer1Result:
    sets, base = {}, {}
    for s in NAMES:
        y, p = _calibrated(n)
        sets[s] = SetData(y, RNG.integers(0, n // 2, n))
        base[s] = p
    jitter = lambda p, k: 1 / (1 + np.exp(-(np.log(p / (1 - p)) + RNG.normal(0, 0.02 * k, len(p)))))  # noqa: E731
    seed_preds = {a: {sd: {s: (base[s] if i == 0 else jitter(base[s], i)) for s in NAMES}
                      for i, sd in enumerate(seeds)} for a in ("RF", "GB")}
    seed_preds["LR"] = {42: base}
    preds = {a: seed_preds[a][42] for a in seed_preds}
    return Layer1Result(None, {}, sets, preds, seed_preds)  # type: ignore[arg-type]


def test_placebo_pair_count_and_zero_for_identical_seed() -> None:
    l1 = _layer1()
    l1.seed_preds["RF"][46] = l1.seed_preds["RF"][42]  # identical pair
    t = placebo_contrasts(l1, "RF", ERAS.prospective, n_boot=10)
    assert len(t) == 10 * 2 * len(ERAS.prospective)
    same = t[t["pair"] == "RF#42-RF#46"]
    assert (same["estimate"] == 0.0).all()
    assert set(t["estimand"]) == {"A", "D"}


def test_spike_in_check_level_shifts_A_not_D_and_drift_shifts_both() -> None:
    l1 = _layer1(n=20_000)
    base = spike_in_check(l1, "RF", 0.0, "level", n_boot=30)
    lvl = spike_in_check(l1, "RF", 0.19, "level", n_boot=30)
    drift = spike_in_check(l1, "RF", 0.19, "drift", n_boot=30)
    key = lambda t, c: t[t["contrast"] == c]["estimate"].to_numpy()  # noqa: E731
    assert np.allclose(key(lvl, "A:RF-GB") - key(base, "A:RF-GB"), 0.19, atol=0.04)
    assert np.allclose(key(lvl, "D:RF-GB") - key(base, "D:RF-GB"), 0.0, atol=0.04)
    assert np.allclose(key(drift, "D:RF-GB") - key(base, "D:RF-GB"), 0.19, atol=0.04)
