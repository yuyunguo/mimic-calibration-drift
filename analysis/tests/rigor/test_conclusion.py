"""A1.2 conclusion rule: wording follows the least favorable estimator (protocol Section 4)."""

from __future__ import annotations

import pytest

from rigor.conclusion import wording

CASES = [
    # t1, t2 (both T2a and T2b), loo_worst, expected key
    (True, True, True, "robust"),
    (False, True, True, "in_expectation"),
    (True, False, True, "t2_binding"),
    (True, False, False, "single_fit"),
    (False, False, True, "bounded_only"),
    (False, False, False, "single_fit"),
    (True, True, False, "single_fit"),
    (False, True, False, "single_fit"),
]


@pytest.mark.parametrize("t1,t2,loo,key", CASES)
def test_wording_table(t1: bool, t2: bool, loo: bool, key: str) -> None:
    assert wording(t1, t2, loo) == key


def test_t2_binding_row_flags_suspicious_combination() -> None:
    # T1 passing while T2 fails should not happen (T2 is narrower); the key says to check it
    assert wording(True, False, True) == "t2_binding"
