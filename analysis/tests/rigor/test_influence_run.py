"""Cell enumeration and registration guard for the A1.2 fit-level runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from rigor.influence_run import cell_keys, global_index, run_influence


def test_72_cells_in_fixed_order() -> None:
    keys = [(db, fs, *k) for db, fs in [("MIMIC", "F1"), ("MIMIC", "F2"), ("eICU", "F1"),
                                        ("eICU", "F2")] for k in cell_keys(db)]
    assert len(keys) == 72
    idx = [global_index(*k) for k in keys]
    assert idx == list(range(72))
    assert cell_keys("MIMIC")[0] == ("slope", "RF-GB", "A", "2017 - 2019")
    assert cell_keys("eICU")[-1] == ("citl", "GB-LR", "D", "2015")


def _repo(path: Path) -> None:
    import subprocess
    for args in (("init", "-q"), ("config", "user.email", "t@example.org"), ("config", "user.name", "t")):
        subprocess.run(["git", *args], cwd=path, check=True, capture_output=True)


def test_runner_refuses_an_untracked_plan_before_touching_any_data(tmp_path: Path) -> None:
    _repo(tmp_path)
    plan = tmp_path / "plan.md"
    plan.write_text("## 13. Version history\n| 2026-10-23 | A1.2 registered |\n")
    # run_dir does not exist: if the guard did not fire first, a FileNotFoundError would surface
    with pytest.raises(RuntimeError, match="not tracked"):
        run_influence("MIMIC", "F1", tmp_path / "no_run_dir", tmp_path / "o", plan_path=plan)


def test_runner_refuses_a_committed_plan_without_the_section_13_row(tmp_path: Path) -> None:
    import subprocess
    _repo(tmp_path)
    plan = tmp_path / "plan.md"
    plan.write_text("## 13. Version history\n| 2026-10-20 | v2 drafted |\n")
    subprocess.run(["git", "add", "-f", "plan.md"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", "plan"], cwd=tmp_path, check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="No Section 13 row registers A1.2"):
        run_influence("MIMIC", "F1", tmp_path / "no_run_dir", tmp_path / "o", plan_path=plan)


def test_mimic_draws_use_all_four_eras_for_stream_compatibility() -> None:
    from rigor.config import ERAS
    from rigor.influence_run import draw_eras
    assert draw_eras("MIMIC") == ERAS.tests and draw_eras("eICU") == ("2015",)


def test_unchanged_columns_reports_only_real_differences() -> None:
    import pandas as pd
    from rigor.influence_run import changed_columns
    old = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"], "c": [0.5, 0.25]})
    new = old.assign(c=[0.5, 0.2500001], extra=[9.0, 9.0])
    assert changed_columns(old, new, tol=1e-9) == ["c"]
    assert changed_columns(old, old.assign(extra=1), tol=1e-9) == []


def test_changed_columns_flags_missing_columns_and_row_mismatch() -> None:
    import pandas as pd
    from rigor.influence_run import changed_columns
    old = pd.DataFrame({"a": [1.0, 2.0], "b": [1, 2]})
    assert changed_columns(old, old[["a"]], tol=1e-9) == ["b"]
    assert changed_columns(old, old.iloc[:1], tol=1e-9) == ["<row count>"]
