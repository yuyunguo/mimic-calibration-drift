"""Patient-grouped paired bootstrap, two-level pooling, and Holm correction (Section 7.3)."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np


class GroupResampler:
    """Draw bootstrap samples of rows by resampling whole groups (patients or hospitals)."""

    def __init__(self, groups: np.ndarray) -> None:
        order = np.argsort(groups, kind="stable")
        sorted_groups = groups[order]
        _, starts, counts = np.unique(sorted_groups, return_index=True, return_counts=True)
        self._order = order
        self._starts = starts
        self._counts = counts
        self.n_groups = len(starts)

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """Row indices for one grouped bootstrap resample."""
        pick = rng.integers(0, self.n_groups, size=self.n_groups)
        counts = self._counts[pick]
        starts = self._starts[pick]
        offsets = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
        positions = np.arange(counts.sum()) + offsets
        return self._order[positions]


def paired_draws(
    y_by_set: Mapping[str, np.ndarray],
    preds_by_set: Mapping[str, Mapping[str, np.ndarray]],
    groups_by_set: Mapping[str, np.ndarray],
    stat: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, np.ndarray]]:
    """Bootstrap a statistic for every model on every evaluation set with shared indices.

    Returns ``{set_name: {model: draws}}``. Within one draw, every model sees the same rows,
    and every evaluation set (for example internal test and an era) is resampled jointly,
    so differences between models and between sets are paired.
    """
    samplers = {s: GroupResampler(g) for s, g in groups_by_set.items()}
    out: dict[str, dict[str, np.ndarray]] = {
        s: {m: np.empty(n_boot) for m in preds_by_set[s]} for s in y_by_set
    }
    for b in range(n_boot):
        for s, sampler in samplers.items():
            idx = sampler.draw(rng)
            y = y_by_set[s][idx]
            for m, p in preds_by_set[s].items():
                out[s][m][b] = stat(y, p[idx])
    return out


def two_sided_p(draws: np.ndarray, floor: float | None = None) -> float:
    """p = 2 * min(P(d <= 0), P(d >= 0)) from bootstrap draws of a difference."""
    d = np.asarray(draws)
    d = d[np.isfinite(d)]
    p = 2.0 * min(np.mean(d <= 0), np.mean(d >= 0))
    lo = 1.0 / len(d) if floor is None else floor
    return float(min(1.0, max(p, lo)))


def percentile_ci(draws: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    d = np.asarray(draws)
    d = d[np.isfinite(d)]
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def holm(pvals: Sequence[float], alpha: float = 0.05) -> list[dict[str, float | bool]]:
    """Holm step-down adjustment; returns adjusted p and rejection flag in input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return [{"p": float(p[i]), "p_holm": float(adj[i]), "reject": bool(adj[i] <= alpha)}
            for i in range(m)]
