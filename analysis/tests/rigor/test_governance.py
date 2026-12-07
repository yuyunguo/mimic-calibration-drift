"""The run guard refuses analyses whose registration is missing, dirty, or uncommitted."""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path

import pytest

from rigor.config import ANCHORS
from rigor.governance import assert_addendum_registered

ROW = "| 2026-10-23 | A1: bounded-null analyses | Yes |\n"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.org")
    _git(tmp_path, "config", "user.name", "t")
    return tmp_path


def _commit(repo: Path, plan: Path) -> None:
    _git(repo, "add", "-f", plan.name)
    _git(repo, "commit", "-q", "-m", "register")


def test_anchor_defaults_are_frozen_values() -> None:
    assert ANCHORS.v1_absolute_gap == 0.19
    assert ANCHORS.risk_margins == (0.005, 0.01, 0.02)
    assert ANCHORS.primary_risk_margin == 0.01
    assert ANCHORS.citl_margin == 0.05
    assert ANCHORS.citl_margin_sensitivity == 0.10
    assert ANCHORS.pairs == (("RF", "GB"), ("RF", "LR"), ("GB", "LR"))
    assert ANCHORS.equivalence_level == 0.90
    assert ANCHORS.spike_deltas == (0.0, 0.10, 0.19)
    with pytest.raises(dataclasses.FrozenInstanceError):
        ANCHORS.citl_margin = 0.1  # type: ignore[misc]


def test_unregistered_plan_raises(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("## 13. Version history\n| 2026-10-20 | v2 drafted |\n")
    _commit(repo, plan)
    with pytest.raises(RuntimeError, match="A1"):
        assert_addendum_registered(plan)


def test_tag_outside_section_13_does_not_count(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("intro mentions A1 here\n| 2026-10-19 | A1 sketch |\n## 13.\n| 2026-10-20 | v2 |\n")
    _commit(repo, plan)
    with pytest.raises(RuntimeError, match="A1"):
        assert_addendum_registered(plan)


def test_untracked_plan_raises(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("## 13.\n" + ROW)
    with pytest.raises(RuntimeError, match="not tracked"):
        assert_addendum_registered(plan)


def test_dirty_plan_raises(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("## 13.\n" + ROW)
    _commit(repo, plan)
    plan.write_text("## 13.\n" + ROW + "| edited after commit |\n")
    with pytest.raises(RuntimeError, match="uncommitted"):
        assert_addendum_registered(plan)


def test_committed_plan_returns_hash(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("## 13.\n" + ROW)
    _commit(repo, plan)
    assert len(assert_addendum_registered(plan)) == 40


def test_tag_match_is_exact_not_prefix(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("## 13.\n| 2026-10-23 | Addendum A1.2 registers outlier protocol |\n")
    _commit(repo, plan)
    assert_addendum_registered(plan, "A1.2")
    with pytest.raises(RuntimeError, match="A1"):
        assert_addendum_registered(plan, "A1")          # A1.2 must not satisfy A1
    with pytest.raises(RuntimeError, match="A1.1"):
        assert_addendum_registered(plan, "A1.1")


def test_tag_with_trailing_period_still_matches(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("## 13.\n| 2026-10-23 | Registers A1. Done |\n")
    _commit(repo, plan)
    assert_addendum_registered(plan, "A1")


def test_code_provenance_reports_commit_and_dirty(repo: Path) -> None:
    from rigor.governance import assert_code_clean, code_provenance
    src = repo / "src"
    src.mkdir()
    (src / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "code")
    p = code_provenance(repo, ("src",))
    assert len(p["code_commit"]) == 40 and p["code_dirty"] is False
    assert assert_code_clean(repo, ("src",)) == p["code_commit"]
    (src / "a.py").write_text("x = 2\n")
    assert code_provenance(repo, ("src",))["code_dirty"] is True
    with pytest.raises(RuntimeError, match="uncommitted"):
        assert_code_clean(repo, ("src",))
    (src / "b.py").write_text("y = 1\n")                 # untracked files count as dirty too
    _git(repo, "checkout", "--", "src/a.py")
    assert code_provenance(repo, ("src",))["code_dirty"] is True


def test_write_manifest_records_provenance_and_input_hashes(repo: Path, tmp_path: Path) -> None:
    import json

    from rigor.governance import write_manifest
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "code")
    inp = tmp_path / "layer1.pkl"
    inp.write_bytes(b"abc")
    out = tmp_path / "out"
    m = write_manifest(out, "manifest.json", inputs=[inp], repo=repo, paths=("src",), step="x")
    saved = json.loads((out / "manifest.json").read_text())
    assert saved == m
    assert len(m["code_commit"]) == 40 and m["code_dirty"] is False and m["step"] == "x"
    assert m["inputs"] == {"layer1.pkl": "ba7816bf8f01cfea"}   # first 16 hex of sha256("abc")


def test_registration_commit_is_the_one_that_introduced_the_row_not_the_last_touch(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("intro mentions A1.2 here\n## 13.\n| 2026-10-20 | v2 |\n")
    _commit(repo, plan)                                       # mention outside Section 13 only
    plan.write_text(plan.read_text() + "| 2026-10-23 | A1.2 registered |\n")
    _commit(repo, plan)
    first = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    plan.write_text(plan.read_text() + "| 2026-10-24 | unrelated clarification |\n")
    _commit(repo, plan)
    assert assert_addendum_registered(plan, "A1.2") == first
    assert len(first) == 40


def test_registration_commit_survives_a_rewritten_row(repo: Path) -> None:
    plan = repo / "plan.md"
    plan.write_text("## 13.\n| 2026-10-23 | A1 first wording |\n")
    _commit(repo, plan)
    first = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    plan.write_text("## 13.\n| 2026-10-23 | A1 reworded row |\n")
    _commit(repo, plan)
    assert assert_addendum_registered(plan, "A1") == first


def test_provenance_fails_closed_outside_a_git_repository(tmp_path: Path) -> None:
    from rigor.governance import assert_code_clean, code_provenance
    with pytest.raises(RuntimeError, match="git"):
        code_provenance(tmp_path, ("src",))
    with pytest.raises(RuntimeError, match="git"):
        assert_code_clean(tmp_path, ("src",))


def test_provenance_fails_closed_before_the_first_commit(repo: Path) -> None:
    from rigor.governance import code_provenance
    with pytest.raises(RuntimeError, match="git"):
        code_provenance(repo, ("src",))


def test_write_manifest_refuses_inputs_whose_names_collide(repo: Path, tmp_path: Path) -> None:
    from rigor.governance import write_manifest
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "code")
    (tmp_path / "f1").mkdir()
    (tmp_path / "f2").mkdir()
    a, b = tmp_path / "f1" / "cells.csv", tmp_path / "f2" / "cells.csv"
    a.write_bytes(b"1")
    b.write_bytes(b"2")
    with pytest.raises(ValueError, match="cells.csv"):
        write_manifest(tmp_path / "o", "m.json", inputs=[a, b], repo=repo, paths=("a.py",))


def test_write_manifest_accepts_explicit_input_names(repo: Path, tmp_path: Path) -> None:
    from rigor.governance import write_manifest
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "code")
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_bytes(b"abc")
    b.write_bytes(b"abc")
    m = write_manifest(tmp_path / "o", "m.json", inputs={"F1/cells.csv": a, "F2/cells.csv": b},
                       repo=repo, paths=("a.py",))
    assert set(m["inputs"]) == {"F1/cells.csv", "F2/cells.csv"}
