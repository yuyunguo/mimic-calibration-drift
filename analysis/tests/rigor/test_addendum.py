"""Phases A, B, and D of Addendum A1 on synthetic fits: guard, tables, and IUT summaries."""

from __future__ import annotations

import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rigor import addendum
from rigor.addendum import (
    run_phase_a, run_phase_b, run_phase_d, summarize_phase_a, summarize_phase_d,
)
from rigor.config import ERAS
from rigor.layer1 import Layer1Result, SetData
from rigor.layer2 import FitPreds

ARCHS = ("RF", "LR", "GB")
NAMES = ("internal_test", *ERAS.tests)


def _synthetic_run(run_dir: Path, seed: int = 0, n: int = 300) -> None:
    rng = np.random.default_rng(seed)
    sets, z = {}, {}
    for s in NAMES:
        z[s] = rng.normal(-2.0, 1.0, n)
        y = (rng.random(n) < 1 / (1 + np.exp(-z[s]))).astype(int)
        sets[s] = SetData(y, rng.integers(0, n // 2, n))

    def make_preds() -> dict[str, dict[str, np.ndarray]]:
        return {a: {s: np.clip(1 / (1 + np.exp(-(z[s] * (1 + 0.1 * i) + rng.normal(0, 0.3, n)))),
                               1e-4, 1 - 1e-4) for s in NAMES} for i, a in enumerate(ARCHS)}

    (run_dir / "fits").mkdir(parents=True)
    base = make_preds()
    seed_preds = {a: {42: base[a], 43: {s: np.clip(p * 1.02, 1e-4, 1 - 1e-4) for s, p in base[a].items()}}
                  for a in ("RF", "GB")}
    seed_preds["LR"] = {42: base["LR"]}
    with open(run_dir / "layer1.pkl", "wb") as fh:
        pickle.dump(Layer1Result(None, {}, sets, {a: seed_preds[a][42] for a in ARCHS}, seed_preds), fh)  # type: ignore[arg-type]
    rows = []
    for r, k in ((0, 0), (0, 1)):
        with open(run_dir / "fits" / f"fit_r{r}_k{k}.pkl", "wb") as fh:
            pickle.dump(FitPreds(r, k, {}, make_preds(), {}, {}), fh)
        rows += [{"tag": f"r{r}k{k}", "arch": a, "set": s, "ici": float(rng.uniform(0, 0.03)),
                  "repeat": r, "fold": k} for a in ARCHS for s in ERAS.prospective]
    pd.DataFrame(rows).to_csv(run_dir / "layer2_fit_metrics.csv", index=False)


def test_phase_a_refuses_unregistered(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "t@x.org"), ("config", "user.name", "t")):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    plan = repo / "plan.md"
    plan.write_text("## 13.\n| 2026-10-20 | v2 |\n")
    subprocess.run(["git", "add", "-f", "plan.md"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", "x"], cwd=repo, check=True, capture_output=True)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="A1"):
        run_phase_a("F1", tmp_path / "missing_run", out, plan_path=plan)
    assert not out.exists()


@pytest.fixture()
def phase_a(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(addendum, "assert_addendum_registered", lambda *_a, **_k: "c" * 40)
    root = tmp_path / "addendum"
    for fs in ("F1", "F2"):
        run = tmp_path / f"run_{fs}"
        _synthetic_run(run, seed=1 if fs == "F1" else 2)
        run_phase_a(fs, run, root / fs, n_boot=10)
    return root


def test_phase_a_writes_expected_tables(phase_a: Path) -> None:
    out = phase_a / "F1"
    for f in ("slope_equivalence", "slope_riskscale", "citl_contrasts", "citl_equivalence",
              "ici_per_fit"):
        assert (out / f"{f}.csv").exists()
    se = pd.read_csv(out / "slope_equivalence.csv")
    assert len(se) == 12 and set(se["metric"]) == {"slope"} and set(se["scale"]) == {"slope"}
    rs = pd.read_csv(out / "slope_riskscale.csv")
    assert set(rs["scale"]) == {"risk"} and {"pass_0.005", "pass_0.01", "pass_0.02"} <= set(rs)
    assert (rs["m_star"] >= 0).all()
    ce = pd.read_csv(out / "citl_equivalence.csv")
    assert set(ce["metric"]) == {"citl"} and {"pass_0.05", "pass_0.1"} <= set(ce)
    man_a = json.loads((out / "manifest.json").read_text())
    assert man_a["registration_commit"] == "c" * 40
    assert len(man_a["code_commit"]) == 40 and isinstance(man_a["code_dirty"], bool)


def test_summarize_phase_a_applies_intersection_union(phase_a: Path) -> None:
    summary = summarize_phase_a(phase_a, ("F1", "F2"))
    assert (phase_a / "iut_summary.csv").exists()
    citl = summary[summary["metric"] == "citl"]
    assert set(citl["n_cells"]) == {4}  # 2 eras x 2 feature sets
    assert {"iut_pass", "margin", "contrast"} <= set(summary)


def test_phase_b_writes_tables_and_refuses_when_unregistered(
    phase_a: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "run_F1"
    out = tmp_path / "b" / "F1"
    run_phase_b("F1", run, out, n_boot_l1=10, n_boot_l2=10)
    pl = pd.read_csv(out / "placebo.csv")
    assert len(pl) == 2 * 1 * 2 * 2  # RF and GB, 1 seed pair, A and D, 2 prospective eras
    sp = pd.read_csv(out / "spike_in.csv")
    assert len(sp) == 2 * 3 * 8 and {"delta", "mode", "shift_vs_delta0"} <= set(sp)
    assert (sp.loc[sp["delta"] == 0.0, "shift_vs_delta0"].abs() < 1e-9).all()
    mde = pd.read_csv(out / "mde.csv")
    assert len(mde) == 12 and {"mde_80", "tail_ratio_90_95", "excess_kurtosis"} <= set(mde)
    assert json.loads((out / "manifest_B.json").read_text())["eicu_read"] is False

    def refuse(*_a: object, **_k: object) -> str:
        raise RuntimeError("A1 not registered")

    monkeypatch.setattr(addendum, "assert_addendum_registered", refuse)
    with pytest.raises(RuntimeError, match="A1"):
        run_phase_b("F1", run, tmp_path / "never", n_boot_l1=10, n_boot_l2=10)
    assert not (tmp_path / "never").exists()


EICU_NAMES = ("internal_test", "2015")


def _synthetic_eicu_run(run_dir: Path, seed: int = 3, n: int = 300) -> dict[str, SetData]:
    """Stored-layout eICU run: sets internal_test/2015, string patient groups, fit metrics."""
    rng = np.random.default_rng(seed)
    sets: dict[str, SetData] = {}
    z = {}
    for s in EICU_NAMES:
        z[s] = rng.normal(-2.0, 1.0, n)
        y = (rng.random(n) < 1 / (1 + np.exp(-z[s]))).astype(int)
        pids = np.array([f"pid{seed}{i:05d}" for i in range(n)], dtype=object)
        sets[s] = SetData(y, pids)

    def make_preds() -> dict[str, dict[str, np.ndarray]]:
        return {a: {s: np.clip(1 / (1 + np.exp(-(z[s] * (1 + 0.1 * i) + rng.normal(0, 0.3, n)))),
                               1e-4, 1 - 1e-4) for s in EICU_NAMES}
                for i, a in enumerate(ARCHS)}

    (run_dir / "fits").mkdir(parents=True)
    with open(run_dir / "layer1.pkl", "wb") as fh:
        pickle.dump(Layer1Result(None, {}, sets, make_preds()), fh)  # type: ignore[arg-type]
    rows = []
    for r, k in ((0, 0), (0, 1)):
        with open(run_dir / "fits" / f"fit_r{r}_k{k}.pkl", "wb") as fh:
            pickle.dump(FitPreds(r, k, {}, make_preds(), {}, {}), fh)
        rows += [{"tag": f"r{r}k{k}", "arch": a, "set": s, "ici": float(rng.uniform(0, 0.03)),
                  "repeat": r, "fold": k} for a in ARCHS for s in EICU_NAMES]
    pd.DataFrame(rows).to_csv(run_dir / "layer2_fit_metrics.csv", index=False)
    return sets


def _eicu_frame(sets: dict[str, SetData], n: int = 300) -> pd.DataFrame:
    """Minimal cohort-frame stand-in: 2014 rows (fresh pids) and 2015 rows in stored order."""
    rng = np.random.default_rng(99)
    era = sets["2015"]
    frame = pd.concat([
        pd.DataFrame({"uniquepid": np.array([f"devpid{i:05d}" for i in range(n)], dtype=object),
                      "hospitalid": rng.integers(100, 110, n), "year": 2014,
                      "died": rng.integers(0, 2, n)}),
        pd.DataFrame({"uniquepid": np.asarray(era.groups), "year": 2015, "died": era.y,
                      "hospitalid": rng.integers(100, 110, len(era.y))}),
    ], ignore_index=True)
    frame["subject_id"] = frame["uniquepid"]  # added by cohort_eicu.build_eicu_frame
    frame["survived_icu_24h"] = 1  # F2 landmark flag; 1 keeps every row
    return frame


@pytest.fixture()
def phase_d(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(addendum, "assert_addendum_registered", lambda *_a, **_k: "c" * 40)
    root = tmp_path / "addendum"
    for fs in ("F1", "F2"):
        run = tmp_path / f"eicu_run_{fs}"
        sets = _synthetic_eicu_run(run, seed=1 if fs == "F1" else 2)
        run_phase_d(fs, run, root / f"eICU_{fs}", n_boot=10, n_boot_l1=10,
                    frame=_eicu_frame(sets))
    return root


def test_phase_d_writes_expected_tables(phase_d: Path) -> None:
    out = phase_d / "eICU_F1"
    for f in ("slope_equivalence.csv", "slope_riskscale.csv", "citl_equivalence.csv",
              "citl_contrasts.csv", "ici_per_fit.csv", "layer1_hospital_slope_equivalence.csv",
              "manifest.json"):
        assert (out / f).exists()
    se = pd.read_csv(out / "slope_equivalence.csv")
    assert len(se) == 6  # 3 pairs x 2 estimands x 1 era
    assert set(se["era"].astype(str)) == {"2015"}  # CSV round-trips the era as int 2015
    assert set(se["metric"]) == {"slope"}
    ce = pd.read_csv(out / "citl_equivalence.csv")
    assert len(ce) == 6 and {"pass_0.05", "pass_0.1"} <= set(ce)
    assert set(pd.read_csv(out / "slope_riskscale.csv")["scale"]) == {"risk"}
    assert len(pd.read_csv(out / "ici_per_fit.csv")) == 6  # 3 pairs x 2 fits
    man = json.loads((out / "manifest.json").read_text())
    assert man["phase"] == "D" and man["eicu_read"] is True
    assert man["eicu_viewed_before_a1_registration"] is False
    assert man["registration_commit"] == "c" * 40 and man["n_fits"] == 2


def test_phase_d_refuses_unregistered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> str:
        raise RuntimeError("A1 not registered")

    monkeypatch.setattr(addendum, "assert_addendum_registered", refuse)
    run = tmp_path / "eicu_run"
    sets = _synthetic_eicu_run(run, seed=7)
    with pytest.raises(RuntimeError, match="A1"):
        run_phase_d("F1", run, tmp_path / "never", n_boot=5, n_boot_l1=5,
                    frame=_eicu_frame(sets))
    assert not (tmp_path / "never").exists()


def test_phase_d_fails_loudly_on_misaligned_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(addendum, "assert_addendum_registered", lambda *_a, **_k: "c" * 40)
    run = tmp_path / "eicu_run"
    sets = _synthetic_eicu_run(run, seed=5)
    frame = _eicu_frame(sets)
    mask = frame["year"] == 2015
    frame.loc[mask, "died"] = 1 - frame.loc[mask, "died"]
    with pytest.raises(RuntimeError, match="align"):
        run_phase_d("F1", run, tmp_path / "never", n_boot=5, n_boot_l1=5, frame=frame)
    assert not (tmp_path / "never").exists()


def test_summarize_phase_d_writes_separate_summary(phase_d: Path) -> None:
    summary = summarize_phase_d(phase_d, ("eICU_F1", "eICU_F2"))
    assert (phase_d / "iut_summary_eicu.csv").exists()
    assert not (phase_d / "iut_summary.csv").exists()  # the MIMIC summary name is untouched
    citl = summary[summary["metric"] == "citl"]
    assert set(citl["n_cells"]) == {2}  # 1 era x 2 feature sets
