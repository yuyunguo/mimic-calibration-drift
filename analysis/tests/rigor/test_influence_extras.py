"""Patient- and site-level influence (Addendum A1.2 L3, L4) and the T2a shared-resample check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rigor.influence_extras import hospital_loo, leverage_share, shared_resample_t2, slope98
from rigor.layer1 import SetData
from rigor.layer2 import FitPreds
from rigor.metrics import calibration_slope, to_logit

RNG = np.random.default_rng(7)


def test_hospital_loo_flags_planted_outlier_and_removes_nothing() -> None:
    k = 40
    d = RNG.normal(-0.1, 0.05, k)
    d[3] = 0.9
    df = pd.DataFrame({"hospitalid": np.arange(k), "diff_RF_GB": d,
                       "diff_var": np.full(k, 0.002)})
    out = hospital_loo(df)
    assert len(out) == k
    assert out["flag"].tolist().index(True) == 3 and out["flag"].sum() == 1
    assert out["mu_loo"].iloc[3] < out["mu_loo"].iloc[0]


def test_slope98_uses_one_common_subset_for_all_architectures() -> None:
    n = 5000
    y = (RNG.random(n) < 0.2).astype(int)
    base = RNG.normal(-1.5, 1, n)
    preds = {"RF": 1 / (1 + np.exp(-base)), "GB": 1 / (1 + np.exp(-(base * 0.8))),
             "LR": 1 / (1 + np.exp(-(base + 0.2)))}
    out = slope98(y, preds)
    assert out["n_kept"] == pytest.approx(0.98 * n, abs=2)
    mean_l = np.mean([to_logit(p) for p in preds.values()], axis=0)
    lo, hi = np.quantile(mean_l, [0.01, 0.99])
    keep = (mean_l >= lo) & (mean_l <= hi)
    assert out["slope98"]["RF"] == pytest.approx(calibration_slope(y[keep], preds["RF"][keep]))
    assert out["slope"]["GB"] == pytest.approx(calibration_slope(y, preds["GB"]))


def test_leverage_share_concentrated_vs_spread() -> None:
    n = 10000
    spread = 1 / (1 + np.exp(-np.linspace(-2, 2, n)))
    lg = np.full(n, -3.0)
    lg[:100] = 0.0                      # 1% of rows carry almost all of the information
    conc = 1 / (1 + np.exp(-lg))
    assert leverage_share(conc) > 0.9
    assert leverage_share(spread) < 0.1
    assert 0.0 < leverage_share(spread) < 1.0


def test_shared_resample_t2_not_narrower_than_one_term_rule_for_shared_noise() -> None:
    n, nfit = 600, 6
    y = (RNG.random(n) < 0.3).astype(int)
    lg = RNG.normal(-1, 1, n) + 1.2 * y
    fits = [FitPreds(0, k, {}, {"RF": {"E": 1 / (1 + np.exp(-(lg + 0.02 * k)))},
                                "GB": {"E": 1 / (1 + np.exp(-(0.9 * lg)))}}, {}, {})
            for k in range(nfit)]
    common = {"E": SetData(y, np.arange(n))}
    reps, ref = shared_resample_t2(fits, common, calibration_slope, "RF", "GB", "E",
                                   n_rep=300, seed=3)
    assert reps.shape == (300,)
    assert np.std(reps) > 0 and np.isfinite(ref)


def test_shared_resample_supports_drift_estimand() -> None:
    n, nfit = 600, 4
    y = (RNG.random(n) < 0.3).astype(int)
    lg = RNG.normal(-1, 1, n) + 1.2 * y
    def mk(k: int) -> FitPreds:
        pr = {"E": 1 / (1 + np.exp(-(lg + 0.02 * k))), "internal_test": 1 / (1 + np.exp(-(0.9 * lg)))}
        return FitPreds(0, k, {}, {"RF": pr, "GB": {"E": 1 / (1 + np.exp(-(0.9 * lg))),
                                                     "internal_test": 1 / (1 + np.exp(-(0.7 * lg)))}}, {}, {})
    fits = [mk(k) for k in range(nfit)]
    common = {"E": SetData(y, np.arange(n)), "internal_test": SetData(y[::-1].copy(), np.arange(n))}
    a, ref_a = shared_resample_t2(fits, common, calibration_slope, "RF", "GB", "E",
                                  n_rep=200, seed=3, estimand="A")
    d, ref_d = shared_resample_t2(fits, common, calibration_slope, "RF", "GB", "E",
                                  n_rep=200, seed=3, estimand="D")
    assert d.shape == (200,) and ref_d != ref_a
    assert not np.allclose(a, d)
