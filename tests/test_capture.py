import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

import reprospec.capture as capture_module
from reprospec import __version__
from reprospec.capture import capture, summarize, tidy_path
from reprospec.cli import main
from reprospec.manifest import Manifest
from reprospec.probes.system import System

from .fakes import FakeSystem

NOON = datetime(2026, 12, 4, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def fake_machine(monkeypatch):
    """Use a fake machine for host and accelerator probes.

    The real probes call slow tools like system_profiler (about a second each
    on a Mac). They have their own tests; test_real_end_to_end below still
    runs them once through capture.
    """
    fake = FakeSystem("linux", machine="x86_64", release="6.8.0", cpu_count=4)
    monkeypatch.setattr(capture_module, "System", lambda: fake)


def test_real_end_to_end():
    manifest, _ = capture(sys.executable, system=System())
    assert manifest.host.os.name
    assert manifest.accelerator.backend in ("cuda", "mps", "rocm", "cpu")
    assert manifest.python.version


# --- assembling the manifest ---------------------------------------------------


def test_capture_combines_all_probes():
    system = FakeSystem("linux", machine="x86_64", release="6.8.0", cpu_count=4)
    manifest, warnings = capture(sys.executable, system=system, now=NOON)
    assert manifest.captured_at == "2026-12-04T12:00:00Z"
    assert manifest.tool.version == __version__
    assert manifest.host.os.kernel == "6.8.0"  # from the host probe
    assert manifest.accelerator.backend == "cpu"  # from the accelerator probe
    assert manifest.python.version  # from the Python probe
    assert "numpy" in manifest.frameworks
    assert warnings == []


def test_capture_is_repeatable():
    first, _ = capture(sys.executable, now=NOON)
    second, _ = capture(sys.executable, now=NOON)
    assert first.to_json() == second.to_json()


def test_captured_manifest_round_trips(tmp_path):
    manifest, _ = capture(sys.executable)
    path = tmp_path / "env.json"
    manifest.save(path)
    assert Manifest.load(path) == manifest


# --- keeping usernames out of manifests -------------------------------------------


@pytest.mark.parametrize(
    "path, home, expected",
    [
        ("/Users/anirudh/proj/.venv/bin/python", "/Users/anirudh", "~/proj/.venv/bin/python"),
        ("/Users/anirudh", "/Users/anirudh/", "~"),
        ("/Users/anirudhx/bin/python", "/Users/anirudh", "/Users/anirudhx/bin/python"),
        ("/opt/venv/bin/python", "/Users/anirudh", "/opt/venv/bin/python"),
        ("/usr/bin/python3", "", "/usr/bin/python3"),
    ],
)
def test_tidy_path(path, home, expected):
    assert tidy_path(path, home) == expected


def test_capture_hides_home_folder():
    home = sys.executable.rsplit("/", 2)[0]  # pretend the venv's parent is home
    manifest, _ = capture(sys.executable, home=home)
    assert manifest.python.executable.startswith("~/")


# --- the summary --------------------------------------------------------------------


def test_summary_mentions_what_matters():
    manifest = Manifest.load(_data("macbook-m3.json"))
    text = "\n".join(summarize(manifest))
    assert "Python 3.12.7, arm64" in text
    assert "Accelerator: mps (Apple M3 Pro)" in text
    assert "numpy 2.1.2, torch 2.5.1" in text
    assert "Rosetta" not in text


def test_summary_flags_rosetta():
    manifest = Manifest.load(_data("macbook-m3.json"))
    manifest.python.arch = "x86_64"
    assert any("Rosetta" in line for line in summarize(manifest))


# --- the command ----------------------------------------------------------------------


def test_cli_writes_file(tmp_path, capsys):
    out = tmp_path / "env.json"
    assert main(["capture", "--python", sys.executable, "-o", str(out)]) == 0
    manifest = Manifest.load(out)
    assert manifest.python.version
    err = capsys.readouterr().err
    assert "Inspected" in err and f"Wrote {out}" in err


def test_cli_prints_json_to_stdout(capsys):
    assert main(["capture", "--python", sys.executable]) == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)  # stdout is pure JSON
    assert data["schema_version"]
    assert "Inspected" in captured.err  # the summary goes to stderr


def test_cli_quiet(tmp_path, capsys):
    out = tmp_path / "env.json"
    assert main(["capture", "-q", "--python", sys.executable, "-o", str(out)]) == 0
    assert capsys.readouterr().err == ""


def test_cli_bad_interpreter_fails_without_writing(tmp_path, capsys):
    out = tmp_path / "env.json"
    code = main(["capture", "--python", str(tmp_path / "nope"), "-o", str(out)])
    assert code == 1
    assert not out.exists()
    assert "error" in capsys.readouterr().err


def test_cli_unwritable_output(tmp_path, capsys):
    out = tmp_path / "no-such-dir" / "env.json"
    assert main(["capture", "-q", "--python", sys.executable, "-o", str(out)]) == 1
    assert "couldn't write" in capsys.readouterr().err


def test_capture_help_lists_options(capsys):
    with pytest.raises(SystemExit):
        main(["capture", "--help"])
    out = capsys.readouterr().out
    assert "--python" in out and "--output" in out


def _data(name: str) -> Path:
    return Path(__file__).parent / "data" / name
