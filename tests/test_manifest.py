import json
from pathlib import Path

import pytest

from reprospec.manifest import (
    SCHEMA_VERSION,
    Accelerator,
    Framework,
    Manifest,
    ManifestError,
    Package,
    normalize_package_name,
)

DATA = Path(__file__).parent / "data"
EXAMPLES = ["macbook-m3.json", "linux-a100.json"]


# --- round trips ------------------------------------------------------------


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_round_trips_byte_identical(name):
    """Loading and re-saving a canonical file must not change a single byte."""
    original = (DATA / name).read_text(encoding="utf-8")
    assert Manifest.from_json(original).to_json() == original


def test_save_and_load(tmp_path):
    m = Manifest.load(DATA / "linux-a100.json")
    out = tmp_path / "copy.json"
    m.save(out)
    assert Manifest.load(out) == m


def test_default_manifest_round_trips():
    m = Manifest()
    assert Manifest.from_json(m.to_json()) == m


# --- canonical ordering -----------------------------------------------------


def test_output_is_sorted_regardless_of_input_order():
    a = Manifest(
        python=_python_with(["torch", "numpy", "aiohttp"]),
        env={"Z_VAR": "1", "A_VAR": "2"},
        frameworks={"torch": Framework(version="2"), "jax": Framework(version="1")},
    )
    b = Manifest(
        python=_python_with(["aiohttp", "torch", "numpy"]),
        env={"A_VAR": "2", "Z_VAR": "1"},
        frameworks={"jax": Framework(version="1"), "torch": Framework(version="2")},
    )
    assert a.to_json() == b.to_json()

    data = json.loads(a.to_json())
    assert [p["name"] for p in data["python"]["packages"]] == ["aiohttp", "numpy", "torch"]
    assert list(data["env"]) == ["A_VAR", "Z_VAR"]
    assert list(data["frameworks"]) == ["jax", "torch"]


def test_field_order_is_fixed():
    keys = list(json.loads(Manifest().to_json()))
    assert keys == [
        "schema_version",
        "captured_at",
        "tool",
        "host",
        "accelerator",
        "python",
        "frameworks",
        "env",
    ]


# --- package names ----------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Scikit_Learn", "scikit-learn"),
        ("scikit.learn", "scikit-learn"),
        ("ruamel.yaml", "ruamel-yaml"),
        ("torch", "torch"),
        ("Pillow", "pillow"),
    ],
)
def test_normalize_package_name(raw, expected):
    assert normalize_package_name(raw) == expected


def test_package_names_normalized_on_construction_and_load():
    assert Package("Scikit_Learn", "1.5").name == "scikit-learn"
    data = _minimal()
    data["python"] = {"packages": [{"name": "Scikit_Learn", "version": "1.5"}]}
    assert Manifest.from_dict(data).package_versions() == {"scikit-learn": "1.5"}


# --- versioning and validation ----------------------------------------------


def test_missing_schema_version_rejected():
    with pytest.raises(ManifestError, match="missing schema_version"):
        Manifest.from_dict({})


def test_newer_major_version_rejected():
    data = _minimal()
    data["schema_version"] = "99.0"
    with pytest.raises(ManifestError, match="upgrade reprospec"):
        Manifest.from_dict(data)


def test_newer_minor_version_and_unknown_fields_accepted():
    """Forward compatibility: a 1.x file with fields we don't know still loads."""
    major = SCHEMA_VERSION.split(".")[0]
    data = _minimal()
    data["schema_version"] = f"{major}.9"
    data["some_future_section"] = {"x": 1}
    data["host"] = {"arch": "arm64", "future_host_field": "y"}
    m = Manifest.from_dict(data)
    assert m.host.arch == "arm64"


def test_unknown_backend_rejected():
    data = _minimal()
    data["accelerator"] = {"backend": "tpu"}
    with pytest.raises(ManifestError, match="unknown accelerator backend"):
        Manifest.from_dict(data)


def test_bad_types_rejected():
    data = _minimal()
    data["host"] = {"cpu": {"physical_cores": "lots"}}
    with pytest.raises(ManifestError, match="physical_cores"):
        Manifest.from_dict(data)

    data = _minimal()
    data["accelerator"] = {"devices": "not-a-list"}
    with pytest.raises(ManifestError, match="must be a list"):
        Manifest.from_dict(data)


def test_invalid_json_and_missing_file(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestError, match="not valid JSON"):
        Manifest.load(bad)
    with pytest.raises(ManifestError, match="missing.json"):
        Manifest.load(tmp_path / "missing.json")


# --- platform specifics -----------------------------------------------------


def test_mac_example_reads_as_mps_without_libc():
    m = Manifest.load(DATA / "macbook-m3.json")
    assert m.accelerator.backend == "mps"
    assert m.host.libc.name == ""
    assert m.is_rosetta is False


def test_linux_example_reads_as_cuda_with_glibc():
    m = Manifest.load(DATA / "linux-a100.json")
    assert m.accelerator.backend == "cuda"
    assert m.accelerator.devices[0].compute_capability == "8.0"
    assert m.host.libc.name == "glibc"
    assert m.is_rosetta is None  # only meaningful on macOS


def test_rosetta_detected():
    m = Manifest.load(DATA / "macbook-m3.json")
    m.python.arch = "x86_64"
    assert m.is_rosetta is True


def test_accelerator_defaults_to_cpu():
    assert Accelerator().backend == "cpu"
    assert Manifest.from_dict(_minimal()).accelerator.backend == "cpu"


# --- helpers ----------------------------------------------------------------


def _minimal() -> dict:
    return {"schema_version": SCHEMA_VERSION}


def _python_with(names):
    from reprospec.manifest import Python

    return Python(packages=[Package(n, "1.0") for n in names])


# --- the run section (schema 1.1) -------------------------------------------------


def test_plain_manifest_has_no_run_section():
    assert "run" not in json.loads(Manifest().to_json())


def test_run_section_round_trips_sorted():
    from reprospec.manifest import Run

    m = Manifest(
        run=Run(
            mode="runtime",
            git_commit="abc",
            seeds={"torch": "1", "seed": "42"},
            data={"b.csv": "sha256:2", "a.csv": "sha256:1"},
            not_imported=["tensorflow", "jax"],
        )
    )
    data = json.loads(m.to_json())
    assert list(data)[-1] == "run"
    assert list(data["run"]["seeds"]) == ["seed", "torch"]
    assert list(data["run"]["data"]) == ["a.csv", "b.csv"]
    assert data["run"]["not_imported"] == ["jax", "tensorflow"]
    assert Manifest.from_json(m.to_json()).run == Manifest.from_dict(data).run
    assert Manifest.from_json(m.to_json()).is_runtime


def test_schema_1_0_files_still_load():
    m = Manifest.load(DATA / "macbook-m3.json")
    assert m.schema_version == "1.0"
    assert not m.is_runtime
    assert m.inspected("torch")
