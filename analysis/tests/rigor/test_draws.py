"""The paired grouped bootstrap runs on any metric and exposes pooled A/D contrast draws."""

from __future__ import annotations

import numpy as np

from rigor.bootstrap import paired_draws
from rigor.config import BOOT
from rigor.evaluate import contrast_draws, draw_table, slope_draw_table
from rigor.layer1 import SetData
from rigor.layer2 import FitPreds
from rigor.metrics import calibration_in_the_large, calibration_slope

ARCHS = ("RF", "GB", "LR")
SETS = ("internal_test", "E1")


def _make(seed: int = 0, n: int = 600) -> tuple[list[FitPreds], dict[str, SetData]]:
    rng = np.random.default_rng(seed)
    common, fits = {}, []
    for s in SETS:
        z = rng.normal(-2.0, 1.0, n)
        y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
        common[s] = SetData(y, rng.integers(0, n // 2, n))
    for r, k in ((0, 0), (0, 1)):
        preds = {a: {s: np.clip(1 / (1 + np.exp(-(rng.normal(-2.0, 1.0 + 0.1 * i, n)))), 1e-4, 1 - 1e-4)
                     for s in SETS} for i, a in enumerate(ARCHS)}
        fits.append(FitPreds(r, k, {}, preds, {}, {}))
    return fits, common


def test_draw_table_slope_matches_direct_paired_draws() -> None:
    fits, common = _make()
    out = draw_table(fits, common, ARCHS, calibration_slope, n_boot=20, eras=("E1",))
    for i, f in enumerate(fits):
        rng = np.random.default_rng(BOOT.seed + 1000 * f.repeat + f.fold)
        want = paired_draws({s: common[s].y for s in SETS},
                            {s: {a: f.preds[a][s] for a in ARCHS} for s in SETS},
                            {s: common[s].groups for s in SETS}, calibration_slope, 20, rng)
        for s in SETS:
            for a in ARCHS:
                assert np.array_equal(out[(s, a)][i], want[s][a])


def test_slope_draw_table_wrapper_unchanged() -> None:
    fits, common = _make()
    a = slope_draw_table(fits, common, ARCHS, n_boot=10, eras=("E1",))
    b = draw_table(fits, common, ARCHS, calibration_slope, n_boot=10, eras=("E1",))
    assert a.keys() == b.keys()
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_citl_draws_paired_across_archs() -> None:
    fits, common = _make()
    for f in fits:  # make GB identical to RF
        f.preds["GB"] = f.preds["RF"]
    out = draw_table(fits, common, ARCHS, calibration_in_the_large, n_boot=10, eras=("E1",))
    assert out[("E1", "RF")].shape == (2, 10)
    assert np.array_equal(out[("E1", "RF")], out[("E1", "GB")])
    assert not np.array_equal(out[("E1", "RF")], out[("E1", "LR")])


def test_contrast_draws_formulas_and_shape() -> None:
    rng = np.random.default_rng(1)
    d = {(s, a): rng.normal(size=(2, 3)) for s in SETS for a in ("RF", "GB")}
    out = contrast_draws(d, (("RF", "GB"),), ("E1",))
    assert set(out) == {("A:RF-GB", "E1"), ("D:RF-GB", "E1")}
    a = d[("E1", "RF")] - d[("E1", "GB")]
    dd = (d[("E1", "RF")] - d[("internal_test", "RF")]) - (d[("E1", "GB")] - d[("internal_test", "GB")])
    assert out[("A:RF-GB", "E1")].shape == (6,)
    assert np.allclose(out[("A:RF-GB", "E1")], a.ravel())
    assert np.allclose(out[("D:RF-GB", "E1")], dd.ravel())
