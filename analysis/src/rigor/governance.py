"""Run guard: refuse analyses whose pre-registration row is missing, untracked, or dirty."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Mapping, Sequence, Union

from .config import ANALYSIS_ROOT

_SECTION_13 = re.compile(r"^##\s+13\b", re.MULTILINE)


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    except OSError as e:
        raise RuntimeError(f"git could not be run in {cwd}: {e}") from e


def _git_out(cwd: Path, *args: str) -> str:
    """stdout of a git command; any failure raises, so provenance never defaults to 'clean'."""
    r = _run(cwd, *args)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {r.stderr.strip()}")
    return r.stdout


def _git(plan_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return _run(plan_path.parent, *args)


def _registers(text: str, tag: str) -> bool:
    """True if a Section 13 table row of ``text`` names ``tag`` as a whole word."""
    section = _SECTION_13.search(text)
    body = text[section.end():] if section else ""
    word = re.compile(rf"(?<![\w.]){re.escape(tag)}(?!\w|\.\d)")
    return any(ln.lstrip().startswith("|") and word.search(ln) for ln in body.splitlines())


def _is_commit(h: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{40}", h))


def assert_addendum_registered(plan_path: Path, tag: str = "A1") -> str:
    """Return the commit that first registered ``tag`` in Section 13 of ``plan_path``.

    Raises:
        RuntimeError: The plan file is not tracked, has uncommitted changes, has no Section 13
            table row naming ``tag`` as a whole word, or git fails.
    """
    plan_path = Path(plan_path).resolve()
    name, parent = plan_path.name, plan_path.parent
    if _git(plan_path, "ls-files", "--error-unmatch", "--", name).returncode != 0:
        raise RuntimeError(f"{name} is not tracked by git; cannot verify {tag}")
    if _git_out(parent, "status", "--porcelain", "--", name).strip():
        raise RuntimeError(f"{name} has uncommitted changes; commit {tag} first")
    if not _registers(plan_path.read_text(encoding="utf-8"), tag):
        raise RuntimeError(f"No Section 13 row registers {tag} in {name}")
    for commit in _git_out(parent, "log", "--reverse", "--format=%H", "--", name).split():
        blob = _run(parent, "show", f"{commit}:./{name}")
        if blob.returncode == 0 and _registers(blob.stdout, tag) and _is_commit(commit):
            return commit
    raise RuntimeError(f"No commit in the history of {name} registers {tag}")


CODE_PATHS: tuple[str, ...] = ("analysis/src/rigor", "analysis/scripts/rigor")


def code_provenance(repo: Path = ANALYSIS_ROOT.parent, paths: tuple[str, ...] = CODE_PATHS
                    ) -> dict[str, object]:
    """Commit of the checked-out code and whether the analysis code differs from it.

    ``code_dirty`` is true for modified, staged, or untracked files under ``paths``.
    """
    head = _git_out(repo, "rev-parse", "HEAD").strip()
    if not _is_commit(head):
        raise RuntimeError(f"git rev-parse HEAD in {repo} returned {head!r}, not a commit hash")
    status = _git_out(repo, "status", "--porcelain", "--", *paths)
    return {"code_commit": head, "code_dirty": bool(status.strip())}


def assert_code_clean(repo: Path = ANALYSIS_ROOT.parent, paths: tuple[str, ...] = CODE_PATHS) -> str:
    """Return the code commit, or raise if the analysis code has uncommitted changes."""
    p = code_provenance(repo, paths)
    if p["code_dirty"]:
        raise RuntimeError("Analysis code has uncommitted changes; commit before running so the "
                           "outputs can be traced to one version")
    return str(p["code_commit"])


def write_manifest(out_dir: Path, name: str, inputs: Union[Sequence[Path], Mapping[str, Path]] = (),
                   repo: Path = ANALYSIS_ROOT.parent, paths: tuple[str, ...] = CODE_PATHS,
                   **extra: object) -> dict[str, object]:
    """Write ``out_dir/name`` with code provenance, input-file hashes (first 16 hex of sha256)
    and ``extra`` fields; returns the manifest.

    ``inputs`` is a mapping of display name to file, or a sequence of files named by their base
    name (a repeated base name raises, so two files can never share one hash entry).
    """
    if isinstance(inputs, Mapping):
        named = {str(k): Path(v) for k, v in inputs.items()}
    else:
        files = [Path(p) for p in inputs]
        names = [p.name for p in files]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"Input files share a base name: {dup}; pass a name-to-path mapping")
        named = dict(zip(names, files))
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {k: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for k, p in named.items()}
    manifest: dict[str, object] = {**code_provenance(repo, paths), "inputs": hashes, **extra}
    (out_dir / name).write_text(json.dumps(manifest, indent=2))
    return manifest
