"""The holdout opens once, and only under the registered conditions (D241, D242)."""

import dataclasses
import json
import subprocess

import pytest

from dfio.evaluation import holdout
from dfio.evaluation.audit import load_audit_config
from dfio.evaluation.holdout import HoldoutLockError, audit_settings, code_hash, open_holdout, open_lock
from dfio.stores import base_settings

CFG = load_audit_config()


def git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A small repository with a committed registration and a finished rehearsal outside git."""
    root = tmp_path / "repo"
    for path, text in ((CFG.registration, "rules"), ("configs/final_audit.yaml", "a: 1"), ("src/dfio/x.py", "x = 1"), (".gitignore", "data/\n")):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8")
    git(tmp_path, "init", "-q", str(root))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "registration")
    rehearsal = root / "data" / "rehearsal"
    rehearsal.mkdir(parents=True)
    (rehearsal / "finished.json").write_text(json.dumps({"code": code_hash(root)}), encoding="utf-8")
    return root, root / "data" / "holdout", rehearsal


def test_opens_once(repo):
    root, out, rehearsal = repo
    lock = open_lock(root, CFG, out, rehearsal)
    saved = json.loads(lock.read_text(encoding="utf-8"))
    assert saved["days"] == "d_1914 to d_1941" and len(saved["commit"]) == 40
    before = lock.read_bytes()
    with pytest.raises(HoldoutLockError, match="opened before"):
        open_lock(root, CFG, out, rehearsal)
    assert lock.read_bytes() == before


def test_a_deleted_lock_does_not_reopen_it(repo):
    root, out, rehearsal = repo
    lock = open_lock(root, CFG, out, rehearsal)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "results")
    lock.unlink()
    git(root, "add", "-A")
    git(root, "commit", "-qm", "remove the lock")
    with pytest.raises(HoldoutLockError, match="opened before"):
        open_lock(root, CFG, out, rehearsal)


def test_existing_results_keep_it_closed(repo):
    root, out, rehearsal = repo
    out.mkdir(parents=True)
    with pytest.raises(HoldoutLockError, match="opened before"):
        open_lock(root, CFG, out, rehearsal)


def refuse(repo, match):
    root, out, rehearsal = repo
    with pytest.raises(HoldoutLockError, match=match):
        open_lock(root, CFG, out, rehearsal)
    assert not (root / CFG.lock).exists()


def test_needs_a_clean_tree(repo):
    (repo[0] / "new.txt").write_text("x")
    refuse(repo, "not clean")


def test_needs_an_unchanged_registration(repo):
    (repo[0] / CFG.registration).write_text("other rules")
    git(repo[0], "commit", "-qam", "change the rules")
    refuse(repo, "never changed")


def test_needs_a_rehearsal_of_the_same_code(repo):
    (repo[0] / "src/dfio/x.py").write_text("x = 2")
    git(repo[0], "commit", "-qam", "code")
    refuse(repo, "rehearsal")


def test_nothing_is_read_without_the_lock(repo, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("data were read")

    monkeypatch.setattr(holdout, "load_known_inputs", forbidden)
    (repo[0] / "new.txt").write_text("x")
    with pytest.raises(HoldoutLockError):
        open_holdout(base_settings(), CFG, repo[1], repo[2], repo[0], log=lambda m: None)
    (repo[0] / "new.txt").unlink()
    with pytest.raises(AssertionError, match="data were read"):
        open_holdout(base_settings(), CFG, repo[1], repo[2], repo[0], log=lambda m: None)
    assert (repo[0] / CFG.lock).is_file()  # the lock comes first, so even a crash counts as opened


def test_code_hash_ignores_line_endings(repo):
    root = repo[0]
    before = code_hash(root)
    (root / "src/dfio/x.py").write_bytes(b"x = 1\r\n")
    a = code_hash(root)
    (root / "src/dfio/x.py").write_bytes(b"x = 1\n")
    assert code_hash(root) == a != before


@pytest.mark.parametrize("end", [CFG.holdout_end, CFG.rehearsal_end])
def test_schedule(end, tmp_path):
    base = base_settings()
    s = audit_settings(base, CFG, end, tmp_path)
    assert s.bt.last_origin + s.bt.horizon == end == s.sim.last_day and s.bt.holdout_start == end + 1
    assert len(s.sim.reviews) == 11 and s.sim.reviews[-3:] == tuple(end - k for k in (28, 21, 14))
    # KPI weeks are governed by the three scored reviews: the first starts 7 days after the first of them
    governed = [r + 7 + 1 for r in s.sim.reviews if r - s.sim.first_review + 7 >= 7 * s.sim.warmup_weeks]
    assert governed == [end - 20, end - 13, end - 6]
    if end == CFG.holdout_end:
        assert governed[0] == 1921
    same = dataclasses.replace(s.bt, **{f.name: getattr(base.bt, f.name) for f in dataclasses.fields(s.bt) if f.name in (
        "output_dir", "first_origin", "last_origin", "step_days", "horizon", "windows", "holdout_start", "holdout_end", "fit_masks", "scenarios", "slices")})  # fmt: skip
    assert same == base.bt  # nothing else changed
    assert s.lgbm == base.lgbm and s.costs == base.costs
