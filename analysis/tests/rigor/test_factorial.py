"""Defect-factorial infrastructure: the ungrouped-split toggle and the 2^4 cell registry."""

from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pytest

from rigor.config import OUTPUT_ROOT
from rigor.factorial import FACTORS, all_cells, cell_dir, cell_id, cell_spec
from rigor.layer1 import run_layer1
from rigor.runner import run_task
from rigor.sensitivity import SPECS, Spec
from rigor.splits import assert_group_disjoint, layer1_split


def _hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()[:16]


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    n = 2000
    return (rng.random(n) < 0.11).astype(int), rng.integers(0, 1200, n)


def test_grouped_default_unchanged() -> None:
    y, g = _data()
    s = layer1_split(y, g)  # indices frozen from the code before the toggle was added
    assert (_hash(s.train), _hash(s.val), _hash(s.test)) == (
        "6f57ffbb1f7cfe73", "bd70e5f01d4a8315", "c9a4f43c3f30313b")
    assert (len(s.train), len(s.val), len(s.test)) == (1402, 298, 300)
    assert_group_disjoint(g, s.train, s.val, s.test)


def test_ungrouped_split_shares_patients_and_keeps_sizes() -> None:
    y, g = _data()
    s = layer1_split(y, g, grouped=False)
    assert (len(s.train), len(s.val), len(s.test)) == (1400, 300, 300)
    with pytest.raises(AssertionError):
        assert_group_disjoint(g, s.train, s.val, s.test)
    assert len(set(s.train) | set(s.val) | set(s.test)) == len(y)


def test_toggle_is_plumbed_through_runners_with_grouped_default() -> None:
    assert inspect.signature(run_layer1).parameters["grouped_split"].default is True
    assert inspect.signature(run_task).parameters["grouped_split"].default is True
    assert Spec("X", "x").grouped_split is True


def test_cell_spec_maps_factors() -> None:
    s = cell_spec(frozenset({"tuning", "leak", "era", "split"}))
    assert s.grids is SPECS["S4"].grids and s.extra_cols == ("n_diagnoses_all",)
    assert s.design == "AYG" and s.grouped_split is False and s.featuresets == ("F1", "F2")
    base = cell_spec(frozenset())
    assert base.grids is None and base.extra_cols == () and base.design == "CAL"
    assert base.grouped_split is True


def test_sixteen_unique_cell_ids() -> None:
    cells = all_cells()
    assert len(cells) == 16 and len({cell_id(c) for c in cells}) == 16
    assert cell_id(frozenset()) == "FX_none"
    assert cell_id(frozenset({"era", "tuning"})) == "FX_tuning+era"
    assert set(FACTORS) == {"tuning", "leak", "era", "split"}


def test_cell_dir_maps_existing_cells() -> None:
    exist = {frozenset(): "CAL_F1_hospital_expire_flag",
             frozenset({"leak"}): "sensitivity/S2_CAL_F1_hospital_expire_flag",
             frozenset({"tuning"}): "sensitivity/S4_CAL_F1_hospital_expire_flag",
             frozenset({"era"}): "sensitivity/S5_AYG_F1_hospital_expire_flag"}
    for cell, rel in exist.items():
        assert cell_dir(cell) == OUTPUT_ROOT / rel
        if not (OUTPUT_ROOT / rel / "layer1.pkl").exists():
            pytest.skip("pre-registered outputs not present")
    assert cell_dir(frozenset({"split"})) == OUTPUT_ROOT / "factorial" / "FX_split"


def test_cell_dir_f2_mirrors_f1_layout() -> None:
    exist = {frozenset(): "CAL_F2_hospital_expire_flag",
             frozenset({"leak"}): "sensitivity/S2_CAL_F2_hospital_expire_flag",
             frozenset({"tuning"}): "sensitivity/S4_CAL_F2_hospital_expire_flag",
             frozenset({"era"}): "sensitivity/S5_AYG_F2_hospital_expire_flag"}
    for cell, rel in exist.items():
        assert cell_dir(cell, featureset="F2") == OUTPUT_ROOT / rel
        if not (OUTPUT_ROOT / rel / "layer1.pkl").exists():
            pytest.skip("pre-registered outputs not present")
    assert cell_dir(frozenset({"split"}), featureset="F2") == OUTPUT_ROOT / "factorial" / "F2" / "FX_split"
    with pytest.raises(ValueError):
        cell_dir(frozenset(), featureset="F3")


# ---- Task 10: Shapley attribution and cell summaries ----

import pickle  # noqa: E402
from pathlib import Path  # noqa: E402

from rigor import factorial  # noqa: E402
from rigor.config import ERAS  # noqa: E402
from rigor.factorial import all_cells as _all, cell_values, shapley, summarize_factorial  # noqa: E402
from rigor.layer1 import Layer1Result, SetData  # noqa: E402


def test_shapley_efficiency() -> None:
    rng = np.random.default_rng(1)
    v = {c: float(rng.normal()) for c in _all()}
    phi = shapley(v)
    assert set(phi) == set(FACTORS)
    assert abs(sum(phi.values()) - (v[frozenset(FACTORS)] - v[frozenset()])) < 1e-12


def test_shapley_additive_game_returns_each_effect() -> None:
    eff = {"tuning": 0.3, "leak": -0.1, "era": 0.05, "split": 0.2}
    v = {c: sum(eff[f] for f in c) for c in _all()}
    phi = shapley(v)
    assert all(abs(phi[f] - eff[f]) < 1e-12 for f in FACTORS)


def test_shapley_pure_interaction_split_equally() -> None:
    v = {c: 1.0 if {"tuning", "leak"} <= c else 0.0 for c in _all()}
    phi = shapley(v)
    assert abs(phi["tuning"] - 0.5) < 1e-12 and abs(phi["leak"] - 0.5) < 1e-12
    assert abs(phi["era"]) < 1e-12 and abs(phi["split"]) < 1e-12


def test_shapley_missing_cell_raises() -> None:
    v = {c: 0.0 for c in _all() if c != frozenset({"era"})}
    with pytest.raises(KeyError):
        shapley(v)


def _l1(seed: int, rf_scale: float = 1.0, n: int = 4000) -> Layer1Result:
    rng = np.random.default_rng(seed)
    sets, base = {}, {}
    for s in ("internal_test", *ERAS.prospective):
        z = rng.normal(-2.0, 1.0, n)
        y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
        sets[s] = SetData(y, rng.integers(0, n // 2, n))
        base[s] = z
    mk = lambda a, sc: {s: np.clip(1 / (1 + np.exp(-(base[s] * sc + rng.normal(0, 0.2, n)))), 1e-4, 1 - 1e-4) for s in sets}  # noqa: E731
    preds = {"RF": mk("RF", rf_scale), "GB": mk("GB", 1.0), "LR": mk("LR", 1.0)}
    return Layer1Result(None, {}, sets, preds, {})  # type: ignore[arg-type]


def test_cell_values_keys_and_sign() -> None:
    low, high = cell_values(_l1(0, 0.7), n_boot=20), cell_values(_l1(0, 1.3), n_boot=20)
    assert set(high) == {("A", e) for e in ERAS.prospective} | {("D", e) for e in ERAS.prospective}
    # RF logits shrunk (0.7) -> larger recalibration slope than GB; stretched (1.3) -> smaller
    assert low[("A", ERAS.prospective[0])] > high[("A", ERAS.prospective[0])]


def test_summarize_factorial_writes_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(factorial, "assert_addendum_registered", lambda *_a, **_k: "c" * 40)
    root = tmp_path / "rigor"
    for i, cell in enumerate(_all()):
        d = factorial.cell_dir(cell, root=root)
        d.mkdir(parents=True)
        with open(d / "layer1.pkl", "wb") as fh:
            pickle.dump(_l1(i, 1.0 + 0.05 * len(cell)), fh)
    out = tmp_path / "out"
    res = summarize_factorial("F1", out, root=root, n_boot=10)
    assert len(res["cells"]) == 16 * 4 and {"ci_low", "ci_high", "cell"} <= set(res["cells"])
    assert set(res["shapley"]["factor"]) == set(FACTORS)
    assert len(res["v1_reproduction"]) == 4 and "v1_value" in res["v1_reproduction"]
    assert {"spearman", "top_factor"} <= set(res["stability"])
    for f in ("factorial_cells", "shapley", "shapley_stability", "v1_reproduction"):
        assert (out / f"{f}.csv").exists()
    # missing cell -> loud failure
    (factorial.cell_dir(frozenset({"era"}), root=root) / "layer1.pkl").unlink()
    with pytest.raises(FileNotFoundError):
        summarize_factorial("F1", tmp_path / "out2", root=root, n_boot=10)
