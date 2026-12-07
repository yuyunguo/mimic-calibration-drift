"""Preprocessing leakage guards and model factory checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.config import FEATURES
from rigor.pipelines import MODEL_FACTORY, Preprocessor, make_estimator, make_preprocessor


@pytest.fixture()
def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({
        "age": rng.integers(18, 91, n).astype(float),
        "hr_first": rng.normal(85, 20, n),
        "creatinine_first": np.abs(rng.normal(1.2, 0.8, n)),
        "n_prior_adm": rng.poisson(1.0, n).astype(float),
    })
    df.loc[rng.random(n) < 0.15, "hr_first"] = np.nan
    df.loc[rng.random(n) < 0.15, "creatinine_first"] = np.nan
    return df


def test_medians_come_from_fit_rows_only(frame: pd.DataFrame) -> None:
    train, test = frame.iloc[:300], frame.iloc[300:].copy()
    test.loc[:, "hr_first"] = 500.0  # extreme test values must not move the fitted medians
    prep = make_preprocessor(list(frame.columns)).fit(train)
    clipped = train["hr_first"].clip(*FEATURES.clip_ranges["hr_first"])
    assert prep.medians_["hr_first"] == pytest.approx(float(np.nanmedian(clipped)))
    before = dict(prep.medians_)
    prep.transform(test)
    assert prep.medians_ == before  # transform never refits


def test_imputes_with_training_median_not_test_median(frame: pd.DataFrame) -> None:
    train, test = frame.iloc[:300], frame.iloc[300:].copy()
    test.loc[test.index[0], "hr_first"] = np.nan
    prep = make_preprocessor(list(frame.columns)).fit(train)
    cols = prep.get_feature_names_out()
    out = prep.transform(test)
    imputed = out[0, cols.index("hr_first")]
    assert imputed == pytest.approx(prep.medians_["hr_first"])
    assert out[0, cols.index("hr_first_missing")] == 1.0


def test_output_dimension_fixed_even_without_missing(frame: pd.DataFrame) -> None:
    train = frame.dropna()
    prep = make_preprocessor(list(frame.columns)).fit(train)
    assert prep.transform(frame).shape[1] == len(prep.get_feature_names_out())
    assert prep.transform(train).shape[1] == prep.transform(frame).shape[1]


def test_clipping_applied(frame: pd.DataFrame) -> None:
    df = frame.copy()
    df.loc[df.index[0], "hr_first"] = 1000.0
    prep = make_preprocessor(list(df.columns)).fit(df)
    out = prep.transform(df)
    assert out[:, prep.get_feature_names_out().index("hr_first")].max() <= 300.0


def test_log1p_on_count_columns(frame: pd.DataFrame) -> None:
    prep = make_preprocessor(list(frame.columns)).fit(frame)
    out = prep.transform(frame)
    idx = prep.get_feature_names_out().index("n_prior_adm")
    assert np.allclose(out[:, idx], np.log1p(frame["n_prior_adm"].to_numpy()))


def test_no_indicator_for_non_measured_columns(frame: pd.DataFrame) -> None:
    names = make_preprocessor(list(frame.columns)).fit(frame).get_feature_names_out()
    assert "age_missing" not in names and "n_prior_adm_missing" not in names
    assert "hr_first_missing" in names


@pytest.mark.parametrize("arch", ["RF", "LR", "GB", "XGB"])
def test_factory_builds_and_fits(arch: str, frame: pd.DataFrame) -> None:
    params = {"RF": {"n_estimators": 20, "max_depth": 3}, "LR": {"C": 1.0},
              "GB": {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1},
              "XGB": {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1}}[arch]
    y = (np.random.default_rng(1).random(len(frame)) < 0.2).astype(int)
    model = make_estimator(arch, params, list(frame.columns), seed=3).fit(frame, y)
    p = model.predict_proba(frame)[:, 1]
    assert p.shape == (len(frame),) and np.all((p >= 0) & (p <= 1))
    assert arch in MODEL_FACTORY


def test_preprocessor_is_sklearn_clone_safe(frame: pd.DataFrame) -> None:
    from sklearn.base import clone
    prep = make_preprocessor(list(frame.columns))
    assert isinstance(clone(prep), Preprocessor)
