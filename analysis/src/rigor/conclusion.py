"""Conclusion rule of Addendum A1.2 (protocol Section 4): wording follows the least favorable
estimator among T1, T2 (T2a and T2b both) and the leave-one-fit-out worst case."""

from __future__ import annotations

WORDING = {
    "robust": "robustly (the claim as stated)",
    "in_expectation": "in expectation over training splits; a single run can exceed it",
    "t2_binding": "the T2 failure is the binding result (T2 is narrower than T1; check for an error)",
    "bounded_only": "bounded-by wording only, with the largest bound",
    "single_fit": "the claim depends on a single fit and is not made",
}


def wording(t1: bool, t2: bool, loo_worst: bool) -> str:
    """Key into :data:`WORDING`; ``t2`` is true only if both T2a and T2b pass."""
    if not loo_worst:
        return "single_fit"
    if t1 and t2:
        return "robust"
    if t2:
        return "in_expectation"
    if t1:
        return "t2_binding"
    return "bounded_only"
