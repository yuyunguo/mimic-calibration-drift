"""Certified-equivalence profile from bootstrap draws (Addendum A1).

The 90% percentile interval approximates two one-sided tests at 0.05. ``m_star`` is the
smallest symmetric margin the data can certify; a claim passes at margin ``m`` only if
``m_star <= m``. Passing across eras and feature sets requires every cell to pass.
"""

from __future__ import annotations

import logging
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import ANCHORS

logger = logging.getLogger(__name__)


def pass_col(margin: float) -> str:
    """Column name holding the pass flag for ``margin``."""
    return f"pass_{margin:g}"


def certified_bound(
    draws: np.ndarray, level: float = ANCHORS.equivalence_level
) -> tuple[float, float, float, int]:
    """Return ``(lo, hi, m_star, n_dropped)`` for the central ``level`` interval of ``draws``.

    Non-finite draws are dropped and counted. ``ValueError`` if none are finite.
    """
    d = np.asarray(draws, dtype=float).ravel()
    finite = d[np.isfinite(d)]
    if finite.size == 0:
        raise ValueError("No finite bootstrap draws")
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(finite, [tail, 1.0 - tail])
    return float(lo), float(hi), float(max(abs(lo), abs(hi))), int(d.size - finite.size)


def equivalence_table(
    draws: Mapping[tuple[str, str], np.ndarray], margins: Sequence[float], scale: str,
    featureset: str,
) -> pd.DataFrame:
    """One row per ``(contrast, era)`` with the certified bound and a pass flag per margin."""
    rows: list[dict[str, object]] = []
    for (contrast, era), d in draws.items():
        lo, hi, m_star, dropped = certified_bound(d)
        arr = np.asarray(d, dtype=float)
        row: dict[str, object] = {
            "featureset": featureset, "contrast": contrast, "era": era, "scale": scale,
            "estimate": float(np.mean(arr[np.isfinite(arr)])), "lo": lo, "hi": hi,
            "m_star": m_star, "n_dropped": dropped,
        }
        for m in margins:
            row[pass_col(m)] = bool(m_star <= m)
        if dropped:
            logger.warning("%s %s %s: %d non-finite draws dropped", featureset, contrast, era,
                           dropped)
        rows.append(row)
    return pd.DataFrame(rows)


def iut_pass(table: pd.DataFrame, margin: float, by: Sequence[str]) -> pd.DataFrame:
    """Intersection-union pass: a group passes only if every cell in it passes."""
    col = pass_col(margin)
    g = table.groupby(list(by), sort=False)[col]
    out = g.all().rename("iut_pass").to_frame()
    out["n_cells"] = g.size()
    return out.reset_index()
