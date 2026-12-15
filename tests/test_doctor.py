from __future__ import annotations

import json
from pathlib import Path

import pytest

from reprospec.cli import main
from reprospec.doctor import Severity, check, format_json, format_text
from reprospec.manifest import Device, Framework, Manifest, Run

from .fakes import FakeSystem

DATA = Path(__file__).parent / "data"
MAC = DATA / "macbook-m3.json"
LINUX = DATA / "linux-a100.json"


def mac() -> Manifest:
    m = Manifest.load(MAC)
    del m.env["PYTORCH_ENABLE_MPS_FALLBACK"]  # start from a healthy Mac
    return m


def linux() -> Manifest:
    return Manifest.load(LINUX)  # a carefully configured CUDA server


def ids(manifest: Manifest, severity: Severity | None = None) -> set[str]:
    return {i.id for i in check(manifest) if severity is None or i.severity == severity}


def problems(manifest: Manifest) -> set[str]:
    """Errors and warnings only."""
    return {i.id for i in check(manifest) if i.severity > Severity.INFO}


# --- healthy environments -------------------------------------------------------------


def test_configured_cuda_server_has_no_issues():
    assert check(linux()) == []


def test_healthy_mac_has_no_problems():
    assert problems(mac()) == set()


def test_cuda_only_settings_are_ignored_on_a_mac():
    """PyTorch's default tf32_cudnn=true means nothing without an NVIDIA GPU."""
    m = mac()
    m.frameworks["torch"].determinism.update(tf32_cudnn="true", cudnn_benchmark="true")
    assert not ids(m) & {"tf32", "cudnn-benchmark", "cublas-workspace"}


# --- Apple Silicon -----------------------------------------------------------------------


def test_rosetta_is_an_error():
    m = mac()
    m.python.arch = "x86_64"
    m.frameworks["torch"].determinism["mps_available"] = "false"
    found = ids(m, Severity.ERROR)
    assert "rosetta" in found
    assert "mps-unavailable" not in found  # Rosetta is the cause; reported once


def test_pytorch_not_using_apple_gpu():
    m = mac()
    m.frameworks["torch"].determinism["mps_available"] = "false"
    assert "mps-unavailable" in ids(m, Severity.ERROR)


def test_pytorch_built_without_mps_gets_specific_fix():
    m = mac()
    m.frameworks["torch"].determinism["mps_available"] = "false"
    m.frameworks["torch"].build["mps_built"] = "false"
    issue = next(i for i in check(m) if i.id == "mps-unavailable")
    assert "MPS support" in issue.fix


def test_mps_fallback_warning():
    m = Manifest.load(MAC)  # the example has PYTORCH_ENABLE_MPS_FALLBACK=1
    assert "mps-fallback" in ids(m, Severity.WARNING)


# --- NVIDIA ----------------------------------------------------------------------------------


def test_cpu_only_pytorch_on_gpu_machine():
    m = linux()
    m.frameworks["torch"].build["cuda"] = "none"
    issue = next(i for i in check(m) if i.id == "cuda-unavailable")
    assert issue.severity == Severity.ERROR
    assert "CPU-only" in issue.message


def test_driver_too_old_for_pytorch():
    m = linux()
    m.frameworks["torch"].build["cuda"] = "13.0"
    assert "cuda-driver-too-old" in ids(m, Severity.ERROR)


def test_minor_version_newer_is_only_info():
    m = linux()
    m.frameworks["torch"].build["cuda"] = "12.6"  # driver supports 12.4
    assert "cuda-minor-compat" in ids(m, Severity.INFO)
    assert problems(m) == set()


def test_cuda_unavailable_for_other_reasons():
    m = linux()
    m.frameworks["torch"].determinism["cuda_available"] = "false"
    assert "cuda-unavailable" in ids(m, Severity.ERROR)


def test_cublas_workspace_warning():
    m = linux()
    del m.env["CUBLAS_WORKSPACE_CONFIG"]
    assert "cublas-workspace" in ids(m, Severity.WARNING)


def test_cudnn_benchmark_warning():
    m = linux()
    m.frameworks["torch"].determinism["cudnn_benchmark"] = "true"
    assert "cudnn-benchmark" in ids(m, Severity.WARNING)


def test_tf32_only_on_gpus_that_support_it():
    m = linux()
    m.frameworks["torch"].determinism["tf32_cudnn"] = "true"
    assert "tf32" in ids(m, Severity.INFO)  # A100 is compute capability 8.0

    m.accelerator.devices = [Device("Tesla V100-SXM2-16GB", 16160, "7.0")]
    assert "tf32" not in ids(m)


def test_tensorflow_op_determinism_on_cuda():
    m = linux()
    m.frameworks["tensorflow"] = Framework(
        version="2.18.0", build={"cuda": "12.5"}, determinism={"op_determinism": "false"}
    )
    assert "tf-op-determinism" in ids(m, Severity.INFO)


# --- frameworks and environment ----------------------------------------------------------


def test_framework_that_failed_to_import():
    m = mac()
    m.frameworks["torch"] = Framework(version="2.5.1")  # version only: the probe failed
    found = ids(m, Severity.ERROR)
    assert "framework-import-failed" in found
    assert "mps-unavailable" not in found  # can't judge a torch we couldn't inspect


def test_deterministic_algorithms_info_only_with_a_gpu():
    m = mac()
    assert "deterministic-algorithms" in ids(m, Severity.INFO)
    m.accelerator.backend = "cpu"
    assert "deterministic-algorithms" not in ids(m)


def test_pythonhashseed_and_threads():
    m = mac()
    del m.env["PYTHONHASHSEED"]
    found = ids(m, Severity.INFO)
    assert {"pythonhashseed", "threads-unpinned"} <= found
    m.env.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="4")
    assert not ids(m) & {"pythonhashseed", "threads-unpinned"}


def test_thread_suggestion_matches_what_pytorch_uses():
    """On an M1, PyTorch uses 4 threads (performance cores), not all 8 cores."""
    m = mac()
    m.host.cpu.physical_cores = 8
    m.frameworks["torch"].determinism["num_threads"] = "4"
    issue = next(i for i in check(m) if i.id == "threads-unpinned")
    assert issue.fix.startswith("export OMP_NUM_THREADS=4 ")

    del m.frameworks["torch"]  # without PyTorch, fall back to the core count
    issue = next(i for i in check(m) if i.id == "threads-unpinned")
    assert issue.fix.startswith("export OMP_NUM_THREADS=8 ")


def test_ignore_skips_checks():
    m = Manifest.load(MAC)
    assert "mps-fallback" not in {i.id for i in check(m, frozenset({"mps-fallback"}))}


def test_issues_are_sorted_most_severe_first():
    m = mac()
    m.python.arch = "x86_64"
    m.env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    severities = [i.severity for i in check(m)]
    assert severities == sorted(severities, reverse=True)


# --- output ----------------------------------------------------------------------------------


def test_text_output():
    text = format_text(check(Manifest.load(MAC)), "mac.json")
    assert text.startswith("Checked: mac.json\n")
    assert "WARNING  mps-fallback" in text
    assert "Fix: " in text
    assert "info hidden" in text
    assert "deterministic-algorithms" not in text  # info is hidden by default
    text.encode("ascii")


def test_text_output_when_healthy():
    text = format_text(check(linux()), "a100.json")
    assert "No problems found." in text


def test_json_output():
    data = json.loads(format_json(check(Manifest.load(MAC)), "mac.json"))
    assert data["counts"]["warning"] == 1
    assert {"severity", "id", "message", "fix"} == set(data["issues"][0])


# --- the command ------------------------------------------------------------------------------


def test_cli_exit_codes(tmp_path, capsys):
    assert main(["doctor", "--manifest", str(LINUX)]) == 0
    assert main(["doctor", "--manifest", str(MAC)]) == 0  # a warning, not an error
    assert main(["doctor", "--manifest", str(MAC), "--fail-on", "warning"]) == 1
    assert (
        main(["doctor", "--manifest", str(MAC), "--fail-on", "warning", "--ignore", "mps-fallback"])
        == 0
    )

    broken = mac()
    broken.python.arch = "x86_64"
    path = tmp_path / "rosetta.json"
    broken.save(path)
    assert main(["doctor", "--manifest", str(path)]) == 1
    assert main(["doctor", "--manifest", str(path), "--fail-on", "never"]) == 0


def test_cli_missing_manifest_is_error_2(tmp_path, capsys):
    assert main(["doctor", "--manifest", str(tmp_path / "missing.json")]) == 2
    assert "missing.json" in capsys.readouterr().err


def test_cli_python_and_manifest_are_exclusive(capsys):
    with pytest.raises(SystemExit):
        main(["doctor", "--python", "python3", "--manifest", str(MAC)])


def test_cli_checks_this_interpreter(monkeypatch, capsys):
    import sys

    import reprospec.capture as capture_module

    monkeypatch.setattr(capture_module, "System", lambda: FakeSystem("linux", cpu_count=2))
    main(["doctor", "--python", sys.executable, "--all"])
    out = capsys.readouterr().out
    assert out.startswith("Checked: ")
    assert "Summary" in out or "No problems found." in out


# --- runtime records ----------------------------------------------------------------------


def runtime_mac(**run) -> Manifest:
    m = mac()
    m.run = Run(mode="runtime", git_commit="a" * 40, git_dirty="false", seeds={"seed": "42"})
    for key, value in run.items():
        setattr(m.run, key, value)
    return m


def test_settings_are_warnings_in_runtime_records():
    """A capture sees defaults (info); a record sees the script's choice (warning)."""
    issue = next(i for i in check(mac()) if i.id == "deterministic-algorithms")
    assert issue.severity == Severity.INFO
    issue = next(i for i in check(runtime_mac()) if i.id == "deterministic-algorithms")
    assert issue.severity == Severity.WARNING
    assert issue.message.startswith("Your script")


def test_missing_seed_and_uncommitted_changes():
    assert not ids(runtime_mac()) & {"no-seed", "uncommitted-changes"}
    m = runtime_mac(seeds={"torch": "1234"}, git_dirty="true")
    assert {"no-seed", "uncommitted-changes"} <= ids(m, Severity.INFO)


def test_run_checks_only_apply_to_runtime_records():
    assert not ids(mac()) & {"no-seed", "uncommitted-changes"}


def test_framework_the_script_never_imported_is_not_a_failure():
    m = runtime_mac(not_imported=["torch"])
    m.frameworks["torch"] = Framework(version="2.5.1")
    found = ids(m)
    assert "framework-import-failed" not in found
    assert "deterministic-algorithms" not in found  # nothing to judge
    assert "mps-unavailable" not in found


def test_control_characters_in_a_manifest_are_not_printed():
    m = mac()
    m.frameworks["torch"] = Framework(version="2.5.1\x1b]0;title\x07")  # import failed
    text = format_text(check(m), "m.json")
    assert "\x1b" not in text and "\x07" not in text
