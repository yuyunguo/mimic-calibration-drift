"""Certified-equivalence profile: a wide interval never passes, and one failing cell blocks a claim."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.equivalence import certified_bound, equivalence_table, iut_pass, pass_col

RNG = np.random.default_rng(0)
N = 200_000


def test_wide_interval_fails_even_if_centered() -> None:
    lo, hi, m_star, _ = certified_bound(RNG.normal(0.0, 0.2, N))
    assert abs(lo + hi) < 0.01 and m_star > 0.3
    t = equivalence_table({("A:RF-GB", "E"): RNG.normal(0.0, 0.2, N)}, (0.05,), "slope", "F1")
    assert not bool(t[pass_col(0.05)].iloc[0])


def test_shifted_narrow_fails() -> None:
    t = equivalence_table({("A:RF-GB", "E"): RNG.normal(0.04, 0.01, N)}, (0.05,), "slope", "F1")
    assert abs(t["hi"].iloc[0] - 0.0565) < 0.002
    assert not bool(t[pass_col(0.05)].iloc[0])


def test_tight_centered_passes() -> None:
    lo, hi, m_star, dropped = certified_bound(RNG.normal(0.0, 0.01, N))
    assert abs(m_star - 0.01645) < 0.001 and dropped == 0
    t = equivalence_table({("D:RF-GB", "E"): RNG.normal(0.0, 0.01, N)}, (0.05,), "citl", "F2")
    assert bool(t[pass_col(0.05)].iloc[0])
    assert t[["featureset", "scale"]].iloc[0].tolist() == ["F2", "citl"]


def test_nonfinite_dropped_and_counted() -> None:
    d = RNG.normal(0.0, 0.01, 1000)
    d[:7] = np.nan
    d[7:10] = np.inf
    lo, hi, m_star, dropped = certified_bound(d)
    assert dropped == 10 and np.isfinite([lo, hi, m_star]).all()


def test_all_nonfinite_raises() -> None:
    with pytest.raises(ValueError):
        certified_bound(np.full(5, np.nan))


def test_iut_one_failing_cell_blocks() -> None:
    col = pass_col(0.05)
    t = pd.DataFrame({"metric": ["citl"] * 4, "contrast": ["D:RF-GB"] * 2 + ["D:RF-LR"] * 2,
                      "era": ["E1", "E2", "E1", "E2"], col: [True, True, True, False]})
    out = iut_pass(t, 0.05, ["metric", "contrast"]).set_index("contrast")
    assert bool(out.loc["D:RF-GB", "iut_pass"]) and not bool(out.loc["D:RF-LR", "iut_pass"])
    assert out.loc["D:RF-LR", "n_cells"] == 2
