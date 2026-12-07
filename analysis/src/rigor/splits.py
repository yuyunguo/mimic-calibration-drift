"""Patient-grouped, outcome-stratified splits (pre-registration Section 6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import SPLITS, SplitSpec


@dataclass(frozen=True)
class DevSplit:
    """Row indices into the development-era frame."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    @property
    def train_val(self) -> np.ndarray:
        return np.sort(np.concatenate([self.train, self.val]))


def layer1_split(
    y: np.ndarray, groups: np.ndarray, spec: SplitSpec = SPLITS, grouped: bool = True
) -> DevSplit:
    """70/15/15 train/validation/test split built from 20 stratified folds.

    ``grouped=False`` ignores patient ids (a deliberate defect used only by the Addendum A1
    factorial); the pre-registered analysis always uses ``grouped=True``.
    """
    n_total = spec.n_train_folds + spec.n_val_folds + spec.n_test_folds
    if n_total != spec.n_folds_layer1:
        raise ValueError("Fold allocation does not sum to n_folds_layer1")
    if grouped:
        sgkf = StratifiedGroupKFold(n_splits=spec.n_folds_layer1, shuffle=True,
                                    random_state=spec.seed)
        folds = [test for _, test in sgkf.split(np.zeros(len(y)), y, groups)]
    else:
        skf = StratifiedKFold(n_splits=spec.n_folds_layer1, shuffle=True, random_state=spec.seed)
        folds = [test for _, test in skf.split(np.zeros(len(y)), y)]
    tr = np.concatenate(folds[: spec.n_train_folds])
    va = np.concatenate(folds[spec.n_train_folds: spec.n_train_folds + spec.n_val_folds])
    te = np.concatenate(folds[spec.n_train_folds + spec.n_val_folds:])
    return DevSplit(np.sort(tr), np.sort(va), np.sort(te))


def outer_folds(
    y: np.ndarray, groups: np.ndarray, spec: SplitSpec = SPLITS
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Repeated grouped stratified K-fold over the given rows (Layer 2 outer loop).

    Yields (repeat, fold, train_idx, heldout_idx) as positions into ``y``.
    """
    for r in range(spec.outer_repeats):
        sgkf = StratifiedGroupKFold(n_splits=spec.outer_folds, shuffle=True,
                                    random_state=spec.seed + 1000 + r)
        for k, (tr, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
            yield r, k, tr, te


def inner_folds(
    y: np.ndarray, groups: np.ndarray, seed: int, n_folds: int = SPLITS.inner_folds
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped stratified folds for nested tuning inside one outer training set."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups))


def assert_group_disjoint(groups: np.ndarray, *index_sets: np.ndarray) -> None:
    """Raise if any patient appears in more than one of the index sets."""
    seen: set = set()
    for idx in index_sets:
        g = set(np.unique(groups[idx]).tolist())
        overlap = seen & g
        if overlap:
            raise AssertionError(f"{len(overlap)} groups shared across partitions")
        seen |= g
