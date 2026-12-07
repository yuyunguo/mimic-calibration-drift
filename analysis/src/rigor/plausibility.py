"""Plausibility audit of clipped values and the S13 value-handling variants (Addendum A1.2, L1).

S13a disables clipping, S13b clips at the 0.5th/99.5th percentiles of the training partition
(in addition to the a-priori bounds applied by the pipeline), S13c sets values outside the
a-priori bounds to missing so the missingness indicator and median imputation handle them.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import FEATURES

logger = logging.getLogger(__name__)

FOLD = 2.0
MIN_CLIPPED = 20


def audit_table(
    frames: Mapping[str, pd.DataFrame], clip: Mapping[str, tuple[float, float]],
) -> pd.DataFrame:
    """Per variable and era: n, missing, below/above bounds, proportion clipped (of observed)."""
    rows = []
    for var, (lo, hi) in clip.items():
        for era, df in frames.items():
            if var not in df:
                continue
            v = df[var].astype(float)
            obs = int(v.notna().sum())
            below, above = int((v < lo).sum()), int((v > hi).sum())
            rows.append({"variable": var, "era": era, "n": len(v), "n_missing": int(v.isna().sum()),
                         "n_below": below, "n_above": above,
                         "prop_clipped": (below + above) / obs if obs else np.nan})
    t = pd.DataFrame(rows)
    flags = []
    for var, g in t.groupby("variable", sort=False):
        p = g.prop_clipped.to_numpy()
        cnt = (g.n_below + g.n_above).to_numpy()
        hit = False
        for i in range(len(g)):
            for j in range(len(g)):
                if i != j and cnt[i] >= MIN_CLIPPED and (p[j] == 0 or p[i] / p[j] > FOLD):
                    hit = True
        flags += [hit] * len(g)
    t["flag"] = flags
    return t


def range_summary(frames: Mapping[str, pd.DataFrame], cols: Sequence[str]) -> pd.DataFrame:
    rows = []
    for era, df in frames.items():
        for c in cols:
            v = df[c].astype(float).dropna()
            q = np.quantile(v, [0.01, 0.5, 0.99]) if len(v) else [np.nan] * 3
            rows.append({"variable": c, "era": era, "n": len(v), "min": v.min(), "p1": q[0],
                         "median": q[1], "p99": q[2], "max": v.max()})
    return pd.DataFrame(rows)


@contextmanager
def unbounded_clip() -> Iterator[None]:
    """Temporarily replace every a-priori clip range with (-inf, inf); keys stay (indicators)."""
    saved = dict(FEATURES.clip_ranges)
    FEATURES.clip_ranges.update({k: (-np.inf, np.inf) for k in saved})
    try:
        yield
    finally:
        FEATURES.clip_ranges.clear()
        FEATURES.clip_ranges.update(saved)


def percentile_bounds(train: pd.DataFrame, cols: Sequence[str]) -> dict[str, tuple[float, float]]:
    """0.5th and 99.5th percentiles of ``train`` (training rows only)."""
    return {c: (float(np.nanpercentile(train[c].astype(float), 0.5)),
                float(np.nanpercentile(train[c].astype(float), 99.5))) for c in cols}


def apply_variant(
    df: pd.DataFrame, variant: str, clip: Mapping[str, tuple[float, float]],
    pct: Mapping[str, tuple[float, float]],
) -> pd.DataFrame:
    """Data-level S13b/S13c transform (S13a is :func:`unbounded_clip`); input is not mutated."""
    out = df.copy()
    if variant == "S13c":
        for c, (lo, hi) in clip.items():
            if c in out:
                v = out[c].astype(float)
                out[c] = v.mask((v < lo) | (v > hi))
    elif variant == "S13b":
        for c, (lo, hi) in pct.items():
            out[c] = out[c].astype(float).clip(lower=lo, upper=hi)
    else:
        raise ValueError(f"No data-level transform for {variant}")
    return out
