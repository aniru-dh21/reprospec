import os
import platform
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

from reprospec.probes import _inside, host
from reprospec.probes import python_env as pe
from reprospec.probes.python_env import ProbeError, default_python, probe_python_env

# --- fake framework packages ----------------------------------------------------

FAKE_TORCH = """
import sys
from types import SimpleNamespace as NS

print("noisy import output that the probe must ignore")
print("more noise", file=sys.stderr)

__version__ = "2.5.1"
version = NS(cuda=None, hip=None)
cuda = NS(is_available=lambda: False, matmul=None)
backends = NS(
    cudnn=NS(version=lambda: None, benchmark=False, deterministic=False, allow_tf32=True),
    mps=NS(is_built=lambda: True, is_available=lambda: True),
    cuda=NS(matmul=NS(allow_tf32=False)),
)
are_deterministic_algorithms_enabled = lambda: False
get_float32_matmul_precision = lambda: "highest"
get_num_threads = lambda: 8
"""

# Dies mid-import without reporting, like a crash in a native extension.
# (os._exit rather than os.abort, which pops up macOS's crash reporter.)
FAKE_CRASHING = "import os\nos._exit(139)\n"

# Never finishes importing.
FAKE_HANGING = "import time\ntime.sleep(60)\n"


def make_site(tmp_path: Path, modules: dict[str, tuple[str, str]]) -> Path:
    """Create a directory of fake packages: {module: (version, source)}."""
    site = tmp_path / "site"
    for module, (version, source) in modules.items():
        pkg = site / module
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(textwrap.dedent(source), encoding="utf-8")
        info = site / f"{module}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {module}\nVersion: {version}\n", encoding="utf-8"
        )
    return site


def env_with(site: Path, **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(site)
    env.update(extra)
    return env


# --- the interpreter and packages ------------------------------------------------


def test_reads_this_interpreter():
    result = probe_python_env(sys.executable)
    assert result.python.version == platform.python_version()
    assert result.python.implementation == platform.python_implementation()
    assert result.python.arch == host.normalize_arch(platform.machine())
    names = [p.name for p in result.python.packages]
    assert "pytest" in names
    assert len(names) == len(set(names)), "duplicate packages"


def test_fake_torch_is_detected_and_read(tmp_path):
    site = make_site(tmp_path, {"torch": ("2.5.1", FAKE_TORCH)})
    result = probe_python_env(sys.executable, env=env_with(site))

    torch = result.frameworks["torch"]
    assert torch.version == "2.5.1"
    assert torch.build == {"cuda": "none", "cudnn": "none", "hip": "none", "mps_built": "true"}
    assert torch.determinism == {
        "cuda_available": "false",
        "mps_available": "true",
        "deterministic_algorithms": "false",
        "float32_matmul_precision": "highest",
        "cudnn_benchmark": "false",
        "cudnn_deterministic": "false",
        "tf32_matmul": "false",
        "tf32_cudnn": "true",
        "num_threads": "8",
    }
    assert result.warnings == []


def test_missing_attributes_are_skipped_not_fatal(tmp_path):
    """An old torch without MPS support simply lacks those fields."""
    old = (
        "from types import SimpleNamespace as NS\n"
        '__version__ = "1.8.0"\n'
        'version = NS(cuda="11.1")\n'
    )
    site = make_site(tmp_path, {"torch": ("1.8.0", old)})
    torch = probe_python_env(sys.executable, env=env_with(site)).frameworks["torch"]
    assert torch.version == "1.8.0"
    assert torch.build == {"cuda": "11.1"}
    assert torch.determinism == {}


def test_crashing_framework_costs_only_its_own_details(tmp_path):
    site = make_site(
        tmp_path,
        {"torch": ("2.5.1", FAKE_TORCH), "jax": ("0.4.35", FAKE_CRASHING)},
    )
    result = probe_python_env(sys.executable, env=env_with(site))
    assert result.frameworks["torch"].determinism["mps_available"] == "true"
    assert result.frameworks["jax"].version == "0.4.35"  # from package metadata
    assert result.frameworks["jax"].build == {}
    assert len(result.warnings) == 1 and result.warnings[0].startswith("jax:")


def test_hanging_framework_times_out(tmp_path, monkeypatch):
    monkeypatch.setattr(pe, "FRAMEWORK_TIMEOUT", 2.0)
    site = make_site(tmp_path, {"tensorflow": ("2.18.0", FAKE_HANGING)})
    result = probe_python_env(sys.executable, env=env_with(site))
    assert result.frameworks["tensorflow"].version == "2.18.0"
    assert "timed out" in result.warnings[0]


def test_tensorflow_macos_distribution_counts_as_tensorflow(tmp_path):
    site = make_site(tmp_path, {"tensorflow": ("2.16.2", '__version__ = "2.16.2"\n')})
    # Rename the distribution to the Apple-specific package name.
    (site / "tensorflow-2.16.2.dist-info").rename(site / "tensorflow_macos-2.16.2.dist-info")
    meta = site / "tensorflow_macos-2.16.2.dist-info" / "METADATA"
    meta.write_text(meta.read_text().replace("Name: tensorflow", "Name: tensorflow-macos"))
    result = probe_python_env(sys.executable, env=env_with(site))
    assert result.frameworks["tensorflow"].version == "2.16.2"


def test_frameworks_not_installed_are_not_probed(tmp_path):
    site = make_site(tmp_path, {})
    result = probe_python_env(sys.executable, env=env_with(site))
    assert "torch" not in result.frameworks
    assert "jax" not in result.frameworks


# --- numpy (real) -----------------------------------------------------------------


def test_real_numpy_math_library_detected():
    pytest.importorskip("numpy")
    numpy = probe_python_env(sys.executable).frameworks["numpy"]
    assert numpy.version
    assert numpy.build.get("blas"), numpy.build
    assert "unknown" not in numpy.build.values(), numpy.build
    print(f"numpy {numpy.version} uses {numpy.build['blas']}")


# --- environment variables ----------------------------------------------------------


def test_only_computation_env_vars_are_recorded(tmp_path):
    env = dict(os.environ)
    for var in _inside.COMPUTATION_ENV_VARS:
        env.pop(var, None)
    env.update(PYTORCH_ENABLE_MPS_FALLBACK="1", OMP_NUM_THREADS="4", SECRET_TOKEN="hunter2")
    result = probe_python_env(sys.executable, env=env)
    assert result.env == {"OMP_NUM_THREADS": "4", "PYTORCH_ENABLE_MPS_FALLBACK": "1"}


def test_quieting_variable_does_not_leak_into_the_record(tmp_path):
    env = dict(os.environ)
    env.pop("TF_CPP_MIN_LOG_LEVEL", None)
    assert "TF_CPP_MIN_LOG_LEVEL" not in probe_python_env(sys.executable, env=env).env


# --- bad interpreters ---------------------------------------------------------------


def test_missing_interpreter_raises(tmp_path):
    with pytest.raises(ProbeError, match="not found"):
        probe_python_env(str(tmp_path / "no-such-python"))


@pytest.mark.skipif(shutil.which("false") is None, reason="needs the `false` command")
def test_program_that_is_not_python_raises():
    with pytest.raises(ProbeError, match="exited with code"):
        probe_python_env(shutil.which("false"))


# --- choosing the interpreter --------------------------------------------------------


def _fake_python(directory: Path, name: str = "python") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / name
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    exe.chmod(0o755)
    return exe


@pytest.mark.skipif(os.name == "nt", reason="POSIX paths")
def test_default_python_prefers_active_virtualenv(tmp_path):
    venv_python = _fake_python(tmp_path / "venv" / "bin")
    path_python = _fake_python(tmp_path / "usr" / "bin", "python3")
    environ = {"VIRTUAL_ENV": str(tmp_path / "venv"), "PATH": str(path_python.parent)}
    assert default_python(environ) == str(venv_python)


@pytest.mark.skipif(os.name == "nt", reason="POSIX paths")
def test_default_python_uses_conda_then_path(tmp_path):
    conda_python = _fake_python(tmp_path / "conda" / "bin")
    path_python = _fake_python(tmp_path / "usr" / "bin", "python3")
    environ = {
        "VIRTUAL_ENV": str(tmp_path / "missing-venv"),
        "CONDA_PREFIX": str(tmp_path / "conda"),
        "PATH": str(path_python.parent),
    }
    assert default_python(environ) == str(conda_python)
    assert default_python({"PATH": str(path_python.parent)}) == str(path_python)


def test_default_python_last_resort_is_own_interpreter(tmp_path):
    assert default_python({"PATH": str(tmp_path)}) == sys.executable


# --- keeping the inside script in sync ----------------------------------------------


def test_inside_arch_table_matches_host_probe():
    assert _inside.ARCH_ALIASES == host._ARCH_ALIASES


def test_inside_script_is_standard_library_only():
    """It runs in environments where nothing else may be installed."""
    import ast

    tree = ast.parse(Path(_inside.__file__).read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else None
    allowed_lazy = {"numpy", "torch", "tensorflow", "jax", "jaxlib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [(node.module or "").split(".")[0]]
        else:
            continue
        for name in names:
            assert name != "reprospec", "inside script must not import reprospec"
            if stdlib is not None and name not in allowed_lazy:
                assert name in stdlib, f"non-stdlib import: {name}"
