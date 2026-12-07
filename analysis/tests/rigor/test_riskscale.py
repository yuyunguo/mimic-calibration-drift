"""Slope bounds mapped to predicted-risk displacement (probability units)."""

from __future__ import annotations

import numpy as np

from rigor.riskscale import risk_bound, risk_displacement

RNG = np.random.default_rng(0)
LOGIT = RNG.normal(-2.0, 0.8, 100_000)


def test_zero_delta_zero_displacement() -> None:
    assert risk_displacement(LOGIT, 0.0) == 0.0


def test_monotone_in_abs_delta() -> None:
    d = [risk_displacement(LOGIT, x) for x in (0.05, 0.10, 0.20)]
    assert d[0] < d[1] < d[2]


def test_small_delta_matches_first_order() -> None:
    delta = 0.01
    p = 1 / (1 + np.exp(-LOGIT))
    want = delta * np.mean(p * (1 - p) * np.abs(LOGIT - LOGIT.mean()))
    assert abs(risk_displacement(LOGIT, delta) - want) < 0.05 * want


def test_wider_logit_spread_larger_displacement() -> None:
    narrow = RNG.normal(-2.0, 0.6, 50_000)
    wide = RNG.normal(-2.0, 1.5, 50_000)
    assert risk_displacement(wide, 0.13) > risk_displacement(narrow, 0.13)


def test_risk_bound_is_conservative_over_vectors_and_signs() -> None:
    narrow = RNG.normal(-2.0, 0.6, 50_000)
    wide = RNG.normal(-2.0, 1.5, 50_000)
    b = risk_bound([narrow, wide], -0.13)
    assert b >= risk_displacement(wide, 0.13) and b >= risk_displacement(wide, -0.13)
    assert b == risk_bound([wide, narrow], 0.13)
