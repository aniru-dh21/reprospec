import json
from pathlib import Path

import pytest

from reprospec.cli import main
from reprospec.diff import ENV_IMPACT, Impact, compare, format_json, format_text
from reprospec.manifest import Device, Framework, Manifest, Package, Run
from reprospec.probes import _inside

DATA = Path(__file__).parent / "data"
MAC = DATA / "macbook-m3.json"
LINUX = DATA / "linux-a100.json"


def mac() -> Manifest:
    return Manifest.load(MAC)


def linux() -> Manifest:
    return Manifest.load(LINUX)


def by_field(findings):
    return {f.field: f for f in findings}


# --- nothing to report -------------------------------------------------------------


def test_identical_manifests_have_no_findings():
    assert compare(mac(), mac()) == []


def test_fields_that_always_differ_are_ignored():
    a, b = mac(), mac()
    b.captured_at = "2030-01-01T00:00:00Z"
    b.tool.version = "9.9.9"
    b.python.executable = "~/elsewhere/.venv/bin/python"
    b.python.packages.append(Package("reprospec", "9.9.9"))
    assert compare(a, b) == []


# --- ordering and structure -----------------------------------------------------------


def test_findings_are_sorted_most_important_first():
    findings = compare(mac(), linux())
    impacts = [f.impact for f in findings]
    assert impacts == sorted(impacts, reverse=True)
    assert findings[0].impact == Impact.CRITICAL


# --- accelerator --------------------------------------------------------------------------


def test_different_backend_is_reported_once():
    found = by_field(compare(mac(), linux()))
    assert found["accelerator.backend"].impact == Impact.CRITICAL
    # Drivers and devices aren't compared across different hardware.
    assert not any(f.startswith("accelerator.versions") for f in found)
    assert "accelerator.devices" not in found


def test_macos_version_matters_on_mps():
    b = mac()
    b.accelerator.versions["macos"] = "15.2"
    found = by_field(compare(mac(), b))
    assert found["accelerator.versions.macos"].impact == Impact.HIGH
    assert "MPS" in found["accelerator.versions.macos"].note


def test_metal_version_is_medium():
    b = mac()
    b.accelerator.versions["metal"] = "4"
    assert by_field(compare(mac(), b))["accelerator.versions.metal"].impact == Impact.MEDIUM


def test_different_apple_chip_is_high():
    b = mac()
    b.accelerator.devices = [Device(name="Apple M1", memory_mb=8192)]
    found = by_field(compare(mac(), b))
    assert found["accelerator.devices"].impact == Impact.HIGH
    assert found["accelerator.devices"].test == "Apple M1"


def test_cuda_compute_capability_is_critical():
    b = linux()
    b.accelerator.devices = [Device("NVIDIA H100 80GB HBM3", 81559, "9.0")]
    found = by_field(compare(linux(), b))
    assert found["accelerator.compute_capability"].impact == Impact.CRITICAL
    assert found["accelerator.devices"].impact == Impact.HIGH


def test_gpu_count_only_is_medium():
    b = linux()
    b.accelerator.devices = b.accelerator.devices * 2
    found = by_field(compare(linux(), b))
    assert found["accelerator.devices"].impact == Impact.MEDIUM
    assert found["accelerator.devices"].test == "2x NVIDIA A100-SXM4-80GB"
    assert "accelerator.compute_capability" not in found


# --- frameworks ---------------------------------------------------------------------------


def test_same_release_different_build():
    b = mac()
    b.frameworks["torch"].version = "2.5.1+cpu"
    f = by_field(compare(mac(), b))["frameworks.torch.version"]
    assert f.impact == Impact.CRITICAL
    assert f.note == "Same release, different build (default vs cpu)."


def test_framework_in_only_one_environment():
    b = mac()
    del b.frameworks["torch"]
    f = by_field(compare(mac(), b))["frameworks.torch"]
    assert f.impact == Impact.CRITICAL
    assert (f.reference, f.test) == ("2.5.1", "(absent)")


def test_numpy_math_library_is_high():
    b = mac()
    b.frameworks["numpy"].build["blas"] = "openblas"
    assert by_field(compare(mac(), b))["frameworks.numpy.build.blas"].impact == Impact.HIGH


def test_gpu_usable_in_only_one_environment_is_critical():
    b = mac()
    b.frameworks["torch"].determinism["mps_available"] = "false"
    f = by_field(compare(mac(), b))["frameworks.torch.mps_available"]
    assert f.impact == Impact.CRITICAL


@pytest.mark.parametrize(
    "key, impact",
    [
        ("tf32_matmul", Impact.HIGH),
        ("deterministic_algorithms", Impact.HIGH),
        ("cudnn_benchmark", Impact.HIGH),
        ("num_threads", Impact.MEDIUM),
    ],
)
def test_framework_settings(key, impact):
    a, b = linux(), linux()
    a.frameworks["torch"].determinism[key] = "1"
    b.frameworks["torch"].determinism[key] = "2"
    assert by_field(compare(a, b))[f"frameworks.torch.{key}"].impact == impact


def test_torch_cuda_build_is_critical():
    b = linux()
    b.frameworks["torch"].build["cuda"] = "12.1"
    f = by_field(compare(linux(), b))["frameworks.torch.build.cuda"]
    assert f.impact == Impact.CRITICAL
    assert "CUDA" in f.note


def test_unknown_framework_still_compared():
    a, b = mac(), mac()
    a.frameworks["mlx"] = Framework(version="0.20")
    b.frameworks["mlx"] = Framework(version="0.21")
    assert by_field(compare(a, b))["frameworks.mlx.version"].impact == Impact.HIGH


# --- Python ---------------------------------------------------------------------------------


def test_rosetta_is_explained():
    b = mac()
    b.python.arch = "x86_64"
    f = by_field(compare(mac(), b))["python.arch"]
    assert f.impact == Impact.HIGH
    assert "Rosetta" in f.note


def test_python_arch_not_repeated_when_host_arch_differs():
    found = by_field(compare(mac(), linux()))
    assert "host.arch" in found
    assert "python.arch" not in found


@pytest.mark.parametrize("version, impact", [("3.13.0", Impact.HIGH), ("3.12.8", Impact.LOW)])
def test_python_version(version, impact):
    b = mac()
    b.python.version = version
    assert by_field(compare(mac(), b))["python.version"].impact == impact


# --- packages -----------------------------------------------------------------------------


def test_numerically_sensitive_package_is_high():
    b = mac()
    b.python.packages = [
        Package(p.name, "1.6.0" if p.name == "scikit-learn" else p.version)
        for p in b.python.packages
    ]
    assert by_field(compare(mac(), b))["packages.scikit-learn"].impact == Impact.HIGH


def test_other_packages_are_low():
    b = mac()
    b.python.packages.append(Package("rich", "13.9.0"))
    f = by_field(compare(mac(), b))["packages.rich"]
    assert f.impact == Impact.LOW
    assert (f.reference, f.test) == ("(absent)", "13.9.0")


def test_framework_packages_are_not_double_reported():
    b = mac()
    b.frameworks["torch"].version = "2.6.0"
    b.python.packages = [
        Package(p.name, "2.6.0" if p.name == "torch" else p.version) for p in b.python.packages
    ]
    found = by_field(compare(mac(), b))
    assert "frameworks.torch.version" in found
    assert "packages.torch" not in found


# --- environment variables ------------------------------------------------------------------


def test_env_var_gets_specific_note():
    b = mac()
    del b.env["PYTORCH_ENABLE_MPS_FALLBACK"]
    f = by_field(compare(mac(), b))["env.PYTORCH_ENABLE_MPS_FALLBACK"]
    assert f.impact == Impact.HIGH
    assert (f.reference, f.test) == ("1", "(unset)")
    assert "CPU" in f.note


def test_thread_count_is_medium():
    b = mac()
    b.env["OMP_NUM_THREADS"] = "4"
    assert by_field(compare(mac(), b))["env.OMP_NUM_THREADS"].impact == Impact.MEDIUM


def test_core_count_matters_less_when_threads_are_pinned():
    a, b = mac(), mac()
    b.host.cpu.logical_cores = 8
    assert by_field(compare(a, b))["host.cpu.logical_cores"].impact == Impact.MEDIUM
    a.env["OMP_NUM_THREADS"] = b.env["OMP_NUM_THREADS"] = "4"
    assert by_field(compare(a, b))["host.cpu.logical_cores"].impact == Impact.LOW


def test_every_recorded_env_var_is_classified():
    assert set(_inside.COMPUTATION_ENV_VARS) <= set(ENV_IMPACT)


# --- output ---------------------------------------------------------------------------------


def test_text_hides_low_unless_asked():
    b = mac()
    b.python.packages.append(Package("rich", "13.9.0"))
    findings = compare(mac(), b)
    text = format_text(findings, "a.json", "b.json")
    assert "packages.rich" not in text
    assert "No differences likely to affect results." in text
    assert "1 low hidden" in text
    assert "packages.rich" in format_text(findings, "a.json", "b.json", show_all=True)


def test_text_summary():
    text = format_text(compare(mac(), linux()), "mac.json", "linux.json")
    assert text.startswith("Reference: mac.json\nCompared:  linux.json\n")
    assert "CRITICAL  accelerator.backend: mps -> cuda" in text
    assert "Summary: " in text


def test_text_is_plain_ascii_apart_from_values():
    """Terminals with a non-UTF-8 locale must be able to print the report."""
    text = format_text(compare(mac(), linux()), "a", "b", show_all=True)
    text.encode("ascii")


def test_json_output():
    data = json.loads(format_json(compare(mac(), linux()), "a", "b"))
    assert data["reference"] == "a" and data["test"] == "b"
    assert data["counts"]["critical"] >= 1
    first = data["findings"][0]
    assert set(first) == {"impact", "field", "reference", "test", "note"}
    assert first["impact"] == "critical"


# --- the command ------------------------------------------------------------------------------


def test_cli_exit_codes(capsys):
    assert main(["diff", str(MAC), str(MAC)]) == 0
    assert main(["diff", str(MAC), str(LINUX)]) == 1
    assert main(["diff", "--fail-on", "never", str(MAC), str(LINUX)]) == 0


def test_cli_fail_on_threshold(tmp_path, capsys):
    b = mac()
    b.frameworks["numpy"].build["blas"] = "openblas"  # one HIGH finding
    path = tmp_path / "b.json"
    b.save(path)
    assert main(["diff", str(MAC), str(path)]) == 1
    assert main(["diff", "--fail-on", "critical", str(MAC), str(path)]) == 0


def test_cli_json(capsys):
    main(["diff", "--json", str(MAC), str(LINUX)])
    assert json.loads(capsys.readouterr().out)["findings"]


def test_cli_missing_file_is_error_2(tmp_path, capsys):
    assert main(["diff", str(MAC), str(tmp_path / "missing.json")]) == 2
    assert "missing.json" in capsys.readouterr().err


# --- runtime records ----------------------------------------------------------------------


def runtime(**overrides) -> Manifest:
    m = mac()
    m.run = Run(
        mode="runtime",
        git_commit="a" * 40,
        git_dirty="false",
        seeds={"seed": "42"},
        data={"data/train.csv": "sha256:" + "1" * 64},
    )
    for key, value in overrides.items():
        setattr(m.run, key, value)
    return m


def test_identical_runtime_records_have_no_findings():
    assert compare(runtime(), runtime()) == []


def test_runtime_vs_capture_is_flagged_once():
    found = by_field(compare(mac(), runtime()))
    assert found["run.mode"].impact == Impact.MEDIUM
    assert (found["run.mode"].reference, found["run.mode"].test) == ("capture", "runtime")
    assert not any(f.startswith("run.") and f != "run.mode" for f in found)


def test_different_data_is_critical():
    b = runtime(data={"data/train.csv": "sha256:" + "2" * 64})
    f = by_field(compare(runtime(), b))["run.data.data/train.csv"]
    assert f.impact == Impact.CRITICAL
    assert f.reference == "sha256:111111111111"  # shortened for display


def test_data_in_only_one_run_is_medium():
    b = runtime(data={})
    assert by_field(compare(runtime(), b))["run.data.data/train.csv"].impact == Impact.MEDIUM


def test_different_seed_and_commit_are_high():
    b = runtime(seeds={"seed": "7"}, git_commit="b" * 40)
    found = by_field(compare(runtime(), b))
    assert found["run.seeds.seed"].impact == Impact.HIGH
    assert found["run.git_commit"].impact == Impact.HIGH


def test_uncommitted_changes_are_medium():
    found = by_field(compare(runtime(), runtime(git_dirty="true")))
    assert found["run.git_dirty"].impact == Impact.MEDIUM


def test_not_imported_framework_compares_version_only():
    a = runtime()
    b = runtime(not_imported=["torch"])
    b.frameworks["torch"] = Framework(version="2.5.1")  # what record() stores
    found = by_field(compare(a, b))
    assert not any(f.startswith("frameworks.torch") for f in found)

    b.frameworks["torch"].version = "2.6.0"
    found = by_field(compare(a, b))
    assert set(f for f in found if f.startswith("frameworks.torch")) == {"frameworks.torch.version"}


def test_control_characters_in_a_manifest_are_not_printed():
    """A crafted manifest must not be able to send terminal escape codes."""
    b = mac()
    b.python.packages.append(Package("evil", "1.0\x1b[2J\x1b[31mhidden\r"))
    text = format_text(compare(mac(), b), "a", "b", show_all=True)
    assert "\x1b" not in text and "\r" not in text
    assert "1.0?[2J?[31mhidden?" in text
