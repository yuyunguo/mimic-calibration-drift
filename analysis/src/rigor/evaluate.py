"""Point metrics, paired bootstrap draws, and the pre-registered contrasts (Section 7)."""

from __future__ import annotations

import logging
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .bootstrap import holm, paired_draws, percentile_ci, two_sided_p
from .config import BOOT, ERAS
from .layer1 import SetData
from .layer2 import FitPreds
from .metrics import calibration_slope, full_metrics

logger = logging.getLogger(__name__)

PROSPECTIVE = ERAS.prospective


def point_table(
    preds: Mapping[str, Mapping[str, np.ndarray]], sets: Mapping[str, SetData], tag: str
) -> pd.DataFrame:
    """Full point metrics for every (architecture, set)."""
    rows = []
    for arch, by_set in preds.items():
        for name, p in by_set.items():
            if name not in sets:
                continue
            rows.append({"tag": tag, "arch": arch, "set": name,
                         **full_metrics(sets[name].y, p)})
    return pd.DataFrame(rows)


def fit_point_table(
    fits: Sequence[FitPreds], common: Mapping[str, SetData], method: Optional[str] = None
) -> pd.DataFrame:
    """Per-fit point metrics (train, heldout, internal test, eras) for the Layer-2 gap table."""
    frames = []
    for f in fits:
        sets = {**common, **{n: SetData(f.y[n], f.groups[n]) for n in f.y}}
        t = point_table(_fit_preds(f, method), sets, f"r{f.repeat}k{f.fold}")
        t["repeat"], t["fold"] = f.repeat, f.fold
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def _fit_preds(f: FitPreds, method: Optional[str]) -> Mapping[str, Mapping[str, np.ndarray]]:
    return f.preds if method is None else f.cal[method]


def draw_table(
    fits: Sequence[FitPreds], common: Mapping[str, SetData], archs: Sequence[str],
    stat: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = BOOT.per_fit, method: Optional[str] = None,
    eras: Sequence[str] = ERAS.tests,
) -> dict[tuple[str, str], np.ndarray]:
    """Bootstrap draws of ``stat``, array (n_fits, n_boot) per (set, arch), paired across archs.

    Resamples the internal test set and every era with shared indices across architectures.
    """
    names = ["internal_test", *eras]
    y = {n: common[n].y for n in names}
    g = {n: common[n].groups for n in names}
    out = {(n, a): np.empty((len(fits), n_boot)) for n in names for a in archs}
    for i, f in enumerate(fits):
        rng = np.random.default_rng(BOOT.seed + 1000 * f.repeat + f.fold)
        src = _fit_preds(f, method)
        preds = {n: {a: src[a][n] for a in archs} for n in names}
        draws = paired_draws(y, preds, g, stat, n_boot, rng)
        for n in names:
            for a in archs:
                out[(n, a)][i] = draws[n][a]
    return out


def slope_draw_table(
    fits: Sequence[FitPreds], common: Mapping[str, SetData], archs: Sequence[str],
    n_boot: int = BOOT.per_fit, method: Optional[str] = None,
    eras: Sequence[str] = ERAS.tests,
) -> dict[tuple[str, str], np.ndarray]:
    """Bootstrap calibration-slope draws (the pre-registered statistic); see :func:`draw_table`."""
    return draw_table(fits, common, archs, calibration_slope, n_boot, method, eras)


def contrast_draws(
    draws: Mapping[tuple[str, str], np.ndarray], pairs: Sequence[tuple[str, str]],
    eras: Sequence[str],
) -> dict[tuple[str, str], np.ndarray]:
    """Pooled 1-D draws of estimands A (absolute) and D (drift), keyed ``("A:RF-GB", era)``."""
    out: dict[tuple[str, str], np.ndarray] = {}
    for a, b in pairs:
        for era in eras:
            sa, sb = draws[(era, a)], draws[(era, b)]
            ia, ib = draws["internal_test", a], draws["internal_test", b]
            out[(f"A:{a}-{b}", era)] = (sa - sb).ravel()
            out[(f"D:{a}-{b}", era)] = ((sa - ia) - (sb - ib)).ravel()
    return out


def _summ(name: str, era: str, est: float, draws: np.ndarray) -> dict[str, float | str]:
    lo, hi = percentile_ci(draws, BOOT.alpha)
    return {"contrast": name, "era": era, "estimate": est, "ci_low": lo, "ci_high": hi,
            "p": two_sided_p(draws)}


def contrast_table(
    draws: Mapping[tuple[str, str], np.ndarray],
    pairs: Sequence[tuple[str, str]] = (("RF", "GB"), ("RF", "LR")),
    eras: Sequence[str] = PROSPECTIVE,
) -> pd.DataFrame:
    """Estimands A (absolute slope) and D (drift) for each pair and prospective era, with Holm."""
    rows: list[dict[str, float | str]] = []
    for a, b in pairs:
        for era in eras:
            sa, sb = draws[(era, a)], draws[(era, b)]
            ia, ib = draws["internal_test", a], draws["internal_test", b]
            A = sa - sb
            D = (sa - ia) - (sb - ib)
            rows.append({**_summ(f"A:{a}-{b}", era, float(A.mean()), A.ravel()), "estimand": "A"})
            rows.append({**_summ(f"D:{a}-{b}", era, float(D.mean()), D.ravel()), "estimand": "D"})
    df = pd.DataFrame(rows)
    adj = holm(df["p"].to_list(), BOOT.alpha)
    df["p_holm"] = [a["p_holm"] for a in adj]
    df["supported"] = [a["reject"] for a in adj]
    return df


def layer1_draw_table(
    sets: Mapping[str, SetData], preds: Mapping[str, Mapping[str, np.ndarray]],
    archs: Sequence[str], eras: Sequence[str], n_boot: int = BOOT.layer1,
    seed: int = BOOT.seed,
    stat: Callable[[np.ndarray, np.ndarray], float] = calibration_slope,
) -> dict[tuple[str, str], np.ndarray]:
    """Slope draws for a single fitted model per architecture, shaped (1, n_boot) per (set, arch)
    so that :func:`contrast_table` applies unchanged (used for Layer-1 and leave-one-region-out)."""
    names = ["internal_test", *eras]
    y = {n: sets[n].y for n in names}
    g = {n: sets[n].groups for n in names}
    p = {n: {a: preds[a][n] for a in archs} for n in names}
    d = paired_draws(y, p, g, stat, n_boot, np.random.default_rng(seed))
    return {(n, a): d[n][a][None, :] for n in names for a in archs}
