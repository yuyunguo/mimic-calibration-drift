"""Leakage-free preprocessing and the model factory (pre-registration Sections 5-6).

All data-dependent preprocessing (medians, missingness indicators) is learned in ``fit`` on the
training rows of a given fit only and applied unchanged afterwards.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import FEATURES, GB_MAX_ROUNDS

logger = logging.getLogger(__name__)

MODEL_FACTORY: dict[str, Callable[..., Any]] = {}


def register_model(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a classifier builder under an architecture name."""
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        MODEL_FACTORY[name] = fn
        return fn
    return decorator


class Preprocessor(BaseEstimator, TransformerMixin):
    """Clip -> median-impute -> add missingness indicators -> log1p counts.

    Medians are computed after clipping, from the fitting rows only. Missingness indicators are
    created for every column in ``indicator_cols`` (a fixed, a-priori list) so the feature
    dimension is identical across folds.
    """

    def __init__(
        self,
        columns: Sequence[str],
        clip_ranges: Optional[dict[str, tuple[float, float]]] = None,
        count_cols: Sequence[str] = (),
        indicator_cols: Sequence[str] = (),
    ) -> None:
        self.columns = tuple(columns)
        self.clip_ranges = clip_ranges or {}
        self.count_cols = tuple(count_cols)
        self.indicator_cols = tuple(indicator_cols)

    def _clip(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[list(self.columns)].astype(float).copy()
        for col, (lo, hi) in self.clip_ranges.items():
            if col in X:
                X[col] = X[col].clip(lower=lo, upper=hi)
        return X

    def fit(self, X: pd.DataFrame, y: Any = None) -> "Preprocessor":
        clipped = self._clip(X)
        self.medians_ = {c: float(np.nanmedian(clipped[c].to_numpy())) if clipped[c].notna().any()
                         else 0.0 for c in self.columns}
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        clipped = self._clip(X)
        parts = []
        out = clipped.copy()
        for c in self.columns:
            out[c] = clipped[c].fillna(self.medians_[c])
        for c in self.count_cols:
            if c in out:
                out[c] = np.log1p(out[c])
        parts.append(out.to_numpy())
        if self.indicator_cols:
            parts.append(clipped[list(self.indicator_cols)].isna().to_numpy().astype(float))
        return np.hstack(parts)

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        return list(self.columns) + [f"{c}_missing" for c in self.indicator_cols]


def make_preprocessor(columns: Sequence[str]) -> Preprocessor:
    """Preprocessor for a predictor set; indicators for every vitals/lab/SOFA column present."""
    measured = [c for c in columns if c in FEATURES.clip_ranges or c == "sofa_day1"]
    counts = [c for c in columns if c in FEATURES.count_cols]
    return Preprocessor(columns, FEATURES.clip_ranges, counts, measured)


@register_model("RF")
def _rf(params: dict[str, Any], seed: int, n_jobs: int = 1) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **params)


@register_model("LR")
def _lr(params: dict[str, Any], seed: int, n_jobs: int = 1) -> LogisticRegression:
    return LogisticRegression(solver="lbfgs", max_iter=5000, random_state=seed, **params)


@register_model("GB")
def _gb(params: dict[str, Any], seed: int, n_jobs: int = 1) -> GradientBoostingClassifier:
    p = {"n_estimators": GB_MAX_ROUNDS, **params}
    return GradientBoostingClassifier(random_state=seed, **p)


@register_model("XGB")
def _xgb(params: dict[str, Any], seed: int, n_jobs: int = 1) -> XGBClassifier:
    p = {"n_estimators": GB_MAX_ROUNDS, **params}
    return XGBClassifier(random_state=seed, n_jobs=n_jobs, tree_method="hist",
                         eval_metric="logloss", verbosity=0, **p)


def make_estimator(
    arch: str, params: dict[str, Any], columns: Sequence[str], seed: int, n_jobs: int = 1
) -> Pipeline:
    """Full pipeline: preprocessing (+ scaling for LR) -> classifier."""
    steps: list[tuple[str, Any]] = [("prep", make_preprocessor(columns))]
    if arch == "LR":
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", MODEL_FACTORY[arch](params, seed, n_jobs)))
    return Pipeline(steps)


def predict_proba1(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Positive-class probability."""
    return model.predict_proba(X)[:, 1]
