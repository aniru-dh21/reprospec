from __future__ import annotations

import hashlib
import random
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

import reprospec
from reprospec import runtime
from reprospec.manifest import Manifest
from reprospec.probes.system import System

from .fakes import FakeSystem

numpy = pytest.importorskip("numpy")


class FakeMachineWithGit(FakeSystem):
    """A fake machine (fast) whose `git` commands really run."""

    def __init__(self):
        super().__init__("linux", machine="x86_64", release="6.8.0", cpu_count=4)

    def run(self, *args, timeout=5.0):
        if args and args[0] == "git":
            return System().run(*args, timeout=timeout)
        return super().run(*args, timeout=timeout)


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    """Each test starts with no remembered seed and no fake modules."""
    monkeypatch.setattr(runtime, "_seed", None)


def fake_torch(seed_log: list | None = None, broken: bool = False) -> NS:
    torch = NS(
        version=NS(cuda=None, hip=None),
        cuda=NS(is_available=lambda: False),
        backends=NS(
            cudnn=NS(version=lambda: None, benchmark=True, deterministic=False, allow_tf32=True),
            mps=NS(is_built=lambda: True, is_available=lambda: True),
            cuda=NS(matmul=NS(allow_tf32=False)),
        ),
        are_deterministic_algorithms_enabled=lambda: True,
        get_float32_matmul_precision=lambda: "high",
        get_num_threads=lambda: 4,
        manual_seed=lambda s: seed_log.append(s) if seed_log is not None else None,
        initial_seed=lambda: 1234,
    )
    if not broken:
        torch.__version__ = "2.5.1"
    return torch


def record(**kwargs) -> Manifest:
    kwargs.setdefault("system", FakeMachineWithGit())
    return reprospec.record(**kwargs)


# --- the basics ---------------------------------------------------------------------


def test_record_describes_this_process():
    m = record()
    assert m.is_runtime
    assert m.python.version == ".".join(map(str, sys.version_info[:3]))
    assert "pytest" in m.package_versions()
    assert m.frameworks["numpy"].version == numpy.__version__  # numpy is imported
    assert m.frameworks["numpy"].build.get("blas")


def test_record_saves_and_round_trips(tmp_path):
    path = tmp_path / "run.json"
    m = record(path=path, notes={"lr": 0.01, "model": "small"})
    assert Manifest.load(path) == m
    assert m.run.notes == {"lr": "0.01", "model": "small"}


def test_record_is_exported_from_the_package():
    assert reprospec.record is runtime.record
    assert reprospec.seed_everything is runtime.seed_everything


# --- seeds ----------------------------------------------------------------------------


def test_seed_everything_makes_runs_repeatable():
    reprospec.seed_everything(42)
    first = (random.random(), numpy.random.rand())
    reprospec.seed_everything(42)
    assert (random.random(), numpy.random.rand()) == first


def test_seed_everything_seeds_imported_torch(monkeypatch):
    log: list = []
    monkeypatch.setitem(sys.modules, "torch", fake_torch(log))
    assert reprospec.seed_everything(7) == 7
    assert log == [7]


def test_seed_is_remembered_by_record():
    reprospec.seed_everything(42)
    assert record().run.seeds == {"seed": "42"}


def test_explicit_seed_wins():
    reprospec.seed_everything(42)
    assert record(seed=3).run.seeds["seed"] == "3"


def test_no_seed_recorded_when_none_given():
    assert "seed" not in record().run.seeds


@pytest.mark.parametrize("bad", [-1, 2**32])
def test_seed_range_is_checked(bad):
    with pytest.raises(ValueError, match="between 0 and"):
        reprospec.seed_everything(bad)


# --- frameworks -------------------------------------------------------------------------


def test_imported_torch_is_read_live(monkeypatch):
    """The point of record(): it sees what the script set, not the defaults."""
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    m = record()
    torch = m.frameworks["torch"]
    assert torch.version == "2.5.1"
    assert torch.determinism["deterministic_algorithms"] == "true"
    assert torch.determinism["cudnn_benchmark"] == "true"
    assert m.run.seeds["torch"] == "1234"  # torch.initial_seed()


def test_installed_but_not_imported_framework(monkeypatch, tmp_path):
    info = tmp_path / "jax-0.4.35.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: jax\nVersion: 0.4.35\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "jax", raising=False)

    m = record()
    assert m.frameworks["jax"].version == "0.4.35"
    assert m.run.not_imported == ["jax"]
    assert not m.inspected("jax")
    assert "jax" not in sys.modules  # record() didn't import it


def test_framework_that_cannot_be_inspected_warns(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", fake_torch(broken=True))
    with pytest.warns(RuntimeWarning, match="torch: couldn't inspect"):
        m = record()
    assert "torch" not in m.frameworks  # no version known either


# --- data fingerprints ------------------------------------------------------------------------


def test_file_fingerprint(tmp_path):
    data = tmp_path / "train.csv"
    data.write_bytes(b"x,y\n1,2\n")
    m = record(data=data, home="")
    expected = "sha256:" + hashlib.sha256(b"x,y\n1,2\n").hexdigest()
    assert m.run.data == {str(data): expected}


def test_folder_fingerprint_tracks_names_and_contents(tmp_path):
    folder = tmp_path / "images"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.png").write_bytes(b"a")
    (folder / "sub" / "b.png").write_bytes(b"b")

    def fingerprint():
        return record(data=folder).run.data.popitem()[1]

    original = fingerprint()
    assert fingerprint() == original  # stable
    (folder / "sub" / "b.png").write_bytes(b"B")
    changed_content = fingerprint()
    assert changed_content != original
    (folder / "sub" / "b.png").rename(folder / "sub" / "c.png")
    assert fingerprint() != changed_content  # renames count too


def test_several_data_paths(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("1")
    b.write_text("2")
    assert len(record(data=[a, b]).run.data) == 2


def test_missing_data_fails_fast(tmp_path, monkeypatch):
    def must_not_probe(*args, **kwargs):
        raise AssertionError("probed before checking the data path")

    monkeypatch.setattr(runtime, "probe_host", must_not_probe)
    with pytest.raises(FileNotFoundError, match="data path not found"):
        reprospec.record(data=tmp_path / "missing.csv")


def test_home_folder_is_hidden_in_paths(tmp_path):
    data = tmp_path / "train.csv"
    data.write_text("1")
    m = record(data=data, home=str(tmp_path))
    assert list(m.run.data) == ["~/train.csv"]


# --- git ---------------------------------------------------------------------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def make_repo(path):
    def git(*args):
        subprocess.run(["git", "-C", str(path), *args], check=True, capture_output=True)

    path.mkdir()
    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "test")
    (path / "train.py").write_text("print('train')\n")
    git("add", "-A")
    git("commit", "-qm", "init")
    return path / "train.py"


@needs_git
def test_git_commit_and_clean_tree(tmp_path, monkeypatch):
    script = make_repo(tmp_path / "project")
    monkeypatch.setattr(sys, "argv", [str(script)])
    m = record()
    assert len(m.run.git_commit) == 40
    assert m.run.git_dirty == "false"
    assert m.run.script.endswith("train.py")


@needs_git
def test_uncommitted_changes_are_noticed(tmp_path, monkeypatch):
    script = make_repo(tmp_path / "project")
    monkeypatch.setattr(sys, "argv", [str(script)])
    (tmp_path / "project" / "untracked.txt").write_text("outputs don't count")
    assert record().run.git_dirty == "false"
    script.write_text("print('changed')\n")
    assert record().run.git_dirty == "true"


def test_outside_a_repository(tmp_path, monkeypatch):
    script = tmp_path / "train.py"
    script.write_text("")
    monkeypatch.setattr(sys, "argv", [str(script)])
    run = record().run
    assert (run.git_commit, run.git_dirty) == ("", "")


def test_interactive_session_has_no_script(monkeypatch):
    monkeypatch.setattr(sys, "argv", [""])
    assert record().run.script == ""
