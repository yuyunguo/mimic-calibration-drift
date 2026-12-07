"""Prior-shift decomposition of calibration-in-the-large (Addendum A1.4): stored predictions only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.layer1 import SetData
from rigor.layer2 import FitPreds
from rigor.metrics import calibration_in_the_large, to_logit
from rigor.prevalence import (
    classify, corrected_citl, corrected_citl_draws, prior_shift, summarize,
)

RNG = np.random.default_rng(7)
ERA = "2020 - 2022"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _era(n: int, offset: float, centre: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Predictions around ``centre`` and labels whose true logit is the prediction plus ``offset``."""
    p = np.clip(RNG.normal(centre, 0.01, n), 0.05, 0.2)
    y = (RNG.random(n) < _sigmoid(to_logit(p) + offset)).astype(int)
    return y, p


def test_prior_shift_is_the_difference_of_logit_prevalences() -> None:
    assert prior_shift(0.10, 0.20) == pytest.approx(np.log(0.2 / 0.8) - np.log(0.1 / 0.9))
    assert prior_shift(0.10, 0.10) == pytest.approx(0.0)
    assert prior_shift(0.10, 0.05) < 0.0


def test_corrected_citl_equals_raw_citl_minus_the_shift() -> None:
    y, p = _era(40_000, 0.30)
    shift = prior_shift(0.10, float(y.mean()))
    direct = calibration_in_the_large(y, _sigmoid(to_logit(p) + shift))
    assert corrected_citl(y, p, 0.10) == pytest.approx(direct, abs=1e-6)
    assert corrected_citl(y, p, 0.10) == pytest.approx(calibration_in_the_large(y, p) - shift, abs=1e-5)


def test_pure_base_rate_change_leaves_no_remainder() -> None:
    y, p = _era(400_000, 0.30)
    assert calibration_in_the_large(y, p) == pytest.approx(0.30, abs=0.03)
    assert abs(corrected_citl(y, p, float(np.mean(p)))) < 0.03


def test_correction_does_not_remove_a_shift_unrelated_to_prevalence() -> None:
    """Labels with the same prevalence as training but over-predicted risk keep their CITL."""
    n = 200_000
    p = np.clip(RNG.normal(0.10, 0.01, n), 0.05, 0.2)
    y = (RNG.random(n) < p).astype(int)
    assert corrected_citl(y, p, float(y.mean())) == pytest.approx(calibration_in_the_large(y, p), abs=1e-5)


def _fit(repeat: int, fold: int, train_prev: float, p: np.ndarray, n_train: int = 1000) -> FitPreds:
    y_tr = np.zeros(n_train, dtype=int)
    y_tr[: int(round(train_prev * n_train))] = 1
    return FitPreds(repeat, fold, {}, {"RF": {"internal_test": p, ERA: p}},
                    {"train": y_tr}, {"train": np.arange(n_train)})


def test_draws_use_each_fits_own_training_prevalence() -> None:
    y, p = _era(3000, 0.30)
    common = {"internal_test": SetData(y, np.arange(len(y))), ERA: SetData(y, np.arange(len(y)))}
    lo = corrected_citl_draws([_fit(0, 0, 0.10, p)], common, ("RF",), (ERA,), 30)
    hi = corrected_citl_draws([_fit(0, 0, 0.20, p)], common, ("RF",), (ERA,), 30)
    d = lo[(ERA, "RF")] - hi[(ERA, "RF")]
    assert d.shape == (1, 30)
    # same rows and resamples; only the training prevalence in the shift differs
    assert np.allclose(d, np.log(0.1 / 0.9) - np.log(0.2 / 0.8), atol=1e-9)


def test_draws_shape_is_fits_by_boot_and_keyed_by_era_and_arch() -> None:
    y, p = _era(2000, 0.0)
    common = {"internal_test": SetData(y, np.arange(len(y))), ERA: SetData(y, np.arange(len(y)))}
    fits = [_fit(0, 0, 0.1, p), _fit(0, 1, 0.1, p), _fit(1, 0, 0.1, p)]
    out = corrected_citl_draws(fits, common, ("RF",), (ERA,), 12)
    assert set(out) == {(ERA, "RF"), ("internal_test", "RF")}
    assert out[(ERA, "RF")].shape == (3, 12)


def _row(arch: str, mean: float, lo: float, hi: float) -> dict[str, object]:
    return {"featureset": "F1", "run": "primary", "era": ERA, "arch": arch,
            "corrected_mean": mean, "corrected_lo": lo, "corrected_hi": hi}


def test_classify_consistent_when_every_interval_sits_inside_the_margin() -> None:
    t = pd.DataFrame([_row("RF", 0.02, -0.05, 0.09), _row("GB", 0.01, -0.06, 0.08),
                      _row("LR", 0.05, -0.02, 0.099)])
    assert classify(t, ERA, 0.10) == "consistent_with_prevalence"


def test_classify_beyond_prevalence_needs_point_and_interval_both() -> None:
    t = pd.DataFrame([_row("RF", 0.14, 0.06, 0.22), _row("GB", 0.01, -0.06, 0.08),
                      _row("LR", 0.02, -0.05, 0.09)])
    assert classify(t, ERA, 0.10) == "beyond_prevalence"
    wide = pd.DataFrame([_row("RF", 0.14, -0.02, 0.30), _row("GB", 0.01, -0.06, 0.08),
                         _row("LR", 0.02, -0.05, 0.09)])
    assert classify(wide, ERA, 0.10) == "descriptive"


def test_classify_negative_remainder_beyond_margin_counts_too() -> None:
    t = pd.DataFrame([_row("RF", -0.15, -0.22, -0.07), _row("GB", 0.0, -0.05, 0.05),
                      _row("LR", 0.0, -0.05, 0.05)])
    assert classify(t, ERA, 0.10) == "beyond_prevalence"


def test_summarize_reports_raw_shift_and_remainder_per_fit_mean() -> None:
    y, p = _era(5000, 0.30)
    common = {"internal_test": SetData(y, np.arange(len(y))), ERA: SetData(y, np.arange(len(y)))}
    fits = [_fit(0, 0, 0.10, p), _fit(0, 1, 0.10, p)]
    t = summarize(fits, common, ("RF",), (ERA,), "F1", "primary", n_boot=40)
    r = t.iloc[0]
    assert r["raw_mean"] - r["shift_mean"] == pytest.approx(r["corrected_mean"], abs=1e-5)
    assert r["corrected_lo"] <= r["corrected_mean"] <= r["corrected_hi"]
    assert r["n_fits"] == 2 and r["arch"] == "RF" and r["era"] == ERA


def test_summarize_interval_is_the_central_90_percent_of_the_pooled_draws() -> None:
    y, p = _era(5000, 0.30)
    common = {"internal_test": SetData(y, np.arange(len(y))), ERA: SetData(y, np.arange(len(y)))}
    fits = [_fit(0, 0, 0.10, p), _fit(0, 1, 0.10, p)]
    r = summarize(fits, common, ("RF",), (ERA,), "F1", "primary", n_boot=200).iloc[0]
    d = corrected_citl_draws(fits, common, ("RF",), (ERA,), 200)[(ERA, "RF")].ravel()
    assert (r["corrected_lo"], r["corrected_hi"]) == pytest.approx(tuple(np.quantile(d, [0.05, 0.95])))
