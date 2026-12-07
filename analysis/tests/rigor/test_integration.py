"""End-to-end Layer 1 / Layer 2 / evaluation on synthetic data with tiny grids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rigor.config import ERAS, SPLITS
from rigor.evaluate import contrast_table, fit_point_table, slope_draw_table
from rigor.layer1 import fit_predict, run_layer1
from rigor.layer2 import run_layer2
from rigor.splits import assert_group_disjoint
from rigor.task import Task
from rigor.tuning import tune

GRIDS = {
    "RF": [{"n_estimators": 15, "max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"}],
    "LR": [{"C": 0.1}, {"C": 1.0}],
    "GB": [{"learning_rate": 0.2, "max_depth": 2, "subsample": 1.0}],
}


def _make_rows(rng: np.random.Generator, n: int, shift: float, start_id: int) -> pd.DataFrame:
    age = rng.integers(18, 91, n).astype(float)
    x1 = rng.normal(size=n)
    lp = -2.3 + 0.03 * (age - 60) + 0.8 * x1 + shift
    return pd.DataFrame({
        "subject_id": start_id + rng.integers(0, int(n * 0.8), n),
        "age": age, "x1": x1,
        "died": (rng.random(n) < 1 / (1 + np.exp(-lp))).astype(int),
    })


@pytest.fixture(scope="module")
def task() -> Task:
    rng = np.random.default_rng(0)
    dev = _make_rows(rng, 1600, 0.0, 0)
    eras = {e: _make_rows(rng, 500, 0.15 * i, 100000 * (i + 1))
            for i, e in enumerate(ERAS.tests)}
    return Task("synthetic", ("age", "x1"), "died", dev, eras)


@pytest.fixture(scope="module")
def l1(task: Task):
    return run_layer1(task, seeds=(42, 43), grids=GRIDS)


def test_layer1_split_is_disjoint_and_internal_test_untouched(task: Task, l1) -> None:
    s = l1.split
    assert_group_disjoint(task.groups_dev, s.train, s.val, s.test)
    for arch in ("RF", "LR", "GB"):
        assert set(l1.preds[arch]) >= {"train", "val", "internal_test", *ERAS.tests}
        assert len(l1.preds[arch]["internal_test"]) == len(s.test)
    assert set(l1.seed_preds["RF"]) == {42, 43} and set(l1.seed_preds["LR"]) == {42}


def test_layer1_internal_test_labels_do_not_affect_fit(task: Task, l1) -> None:
    """With the split held fixed, flipping internal-test labels changes nothing that is fitted.

    (``layer1_split`` stratifies on the outcome, so labels must be flipped *after* the split.)
    """
    flipped = task.dev.copy()
    flipped.loc[l1.split.test, "died"] = 1 - flipped.loc[l1.split.test, "died"]
    train = flipped.iloc[l1.split.train]
    sets = {"val": flipped.iloc[l1.split.val], "era": task.eras["2017 - 2019"]}
    for arch in ("RF", "LR", "GB"):
        t = tune(arch, flipped, flipped["died"].to_numpy(), [(l1.split.train, l1.split.val)],
                 task.cols, SPLITS.seed, grid=GRIDS[arch])
        assert t.params == l1.tuned[arch].params
        assert t.cv_logloss == l1.tuned[arch].cv_logloss
        p = fit_predict(arch, t, task.cols, train, "died", SPLITS.seed, sets)
        assert np.array_equal(p["val"], l1.preds[arch]["val"])
        assert np.array_equal(p["era"], l1.preds[arch]["2017 - 2019"])


@pytest.fixture(scope="module")
def l2(task: Task, l1, tmp_path_factory):
    d = tmp_path_factory.mktemp("l2")
    return d, run_layer2(task, l1.split, d, grids=GRIDS, n_jobs=2)


def test_layer2_has_25_patient_disjoint_fits(task: Task, l1, l2) -> None:
    _, fits = l2
    assert len(fits) == 25
    for f in fits:
        assert_group_disjoint(np.concatenate([f.groups["train"], f.groups["heldout"]]),
                              np.arange(len(f.groups["train"])),
                              np.arange(len(f.groups["train"]), len(f.groups["train"])
                                        + len(f.groups["heldout"])))
        g_tr, g_he = set(f.groups["train"].tolist()), set(f.groups["heldout"].tolist())
        assert not g_tr & g_he
        assert len(f.preds["RF"]["internal_test"]) == len(l1.split.test)


def test_layer2_never_uses_internal_test_rows(task: Task, l1, l2) -> None:
    tv_groups = set(task.groups_dev[l1.split.train_val].tolist())
    test_groups = set(task.groups_dev[l1.split.test].tolist())
    assert not tv_groups & test_groups
    _, fits = l2
    for f in fits:
        assert not (set(f.groups["train"].tolist()) | set(f.groups["heldout"].tolist())) \
            & test_groups


def test_layer2_resumes_from_disk_without_refitting(task: Task, l1, l2) -> None:
    d, fits = l2
    mtimes = {p.name: p.stat().st_mtime_ns for p in d.glob("fit_*.pkl")}
    again = run_layer2(task, l1.split, d, grids=GRIDS, n_jobs=2)
    assert {p.name: p.stat().st_mtime_ns for p in d.glob("fit_*.pkl")} == mtimes
    assert np.array_equal(again[0].preds["GB"]["2020 - 2022"], fits[0].preds["GB"]["2020 - 2022"])


def test_layer2_reproducible(task: Task, l1, l2, tmp_path: Path) -> None:
    _, fits = l2
    other = run_layer2(task, l1.split, tmp_path, grids=GRIDS, n_jobs=2)
    for a, b in zip(fits[:3], other[:3]):
        for arch in ("RF", "LR", "GB"):
            assert np.array_equal(a.preds[arch]["internal_test"], b.preds[arch]["internal_test"])


def test_contrast_table_shape_and_holm(task: Task, l1, l2) -> None:
    _, fits = l2
    common = {n: l1.sets[n] for n in ("internal_test", *ERAS.tests)}
    draws = slope_draw_table(fits[:4], common, ("RF", "LR", "GB"), n_boot=20)
    tab = contrast_table(draws)
    assert len(tab) == 8 and set(tab["estimand"]) == {"A", "D"}
    assert (tab["p_holm"] >= tab["p"] - 1e-12).all()
    assert tab[["estimate", "ci_low", "ci_high"]].notna().all().all()
    assert (tab["ci_low"] <= tab["ci_high"]).all()


def test_fit_point_table_has_gap_sets(task: Task, l1, l2) -> None:
    _, fits = l2
    common = {n: l1.sets[n] for n in ("internal_test", *ERAS.tests)}
    tab = fit_point_table(fits[:2], common)
    assert {"train", "heldout", "internal_test"} <= set(tab["set"])
    assert {"slope", "citl", "ici", "log_loss", "auroc", "accuracy"} <= set(tab.columns)


def test_platt_on_validation_set_is_exactly_calibrated_there(l1) -> None:
    from rigor.metrics import calibration_in_the_large, calibration_slope
    for arch in ("RF", "LR", "GB"):
        y, p = l1.sets["val"].y, l1.cal["platt"][arch]["val"]
        assert calibration_slope(y, p) == pytest.approx(1.0, abs=1e-3)
        assert abs(calibration_in_the_large(y, p)) < 1e-3
        assert set(l1.cal) == {"platt", "iso"}


def test_isotonic_is_monotone_in_raw_probability(l1) -> None:
    for arch in ("RF", "LR", "GB"):
        raw, cal = l1.preds[arch]["2017 - 2019"], l1.cal["iso"][arch]["2017 - 2019"]
        order = np.argsort(raw, kind="stable")
        assert np.all(np.diff(cal[order]) >= -1e-12)


def test_layer2_calibration_arm_present_and_uses_stored_raw_params(l2) -> None:
    _, fits = l2
    f = fits[0]
    assert set(f.cal) == {"platt", "iso"}
    for arch in ("RF", "LR", "GB"):
        assert set(f.cal["platt"][arch]) == set(f.preds[arch])
        assert isinstance(f.tuned[arch]["params"], dict)
    assert isinstance(f.tuned["GB"]["rounds"], int)
