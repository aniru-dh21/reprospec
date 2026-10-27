"""The manifest: reprospec's data contract.

A manifest is a JSON snapshot of an ML environment. `capture` writes one,
`diff` compares two, and `doctor` checks one. Because people commit manifests
to git and read them by hand, the file format follows three rules:

1. Field order is fixed (the order of the dataclass fields below).
2. Lists and maps are sorted, so the same environment always produces a
   byte-identical file.
3. The file carries a schema version. Readers reject newer major versions and
   ignore unknown fields,so minor additions stay backward compatible.

Only the standard is used, and the code supports Python 3.9.
"""

import re
from dataclasses import dataclass, field
from typing import Any

# "MAJOR.MINOR". Bump MINOR for added optional fields (old readers can still
# load the file). Bump MAJOR for anything that changes or removes a field.
SCHEMA_VERSION = "1.0"

# Accelerator backends reprospec knows about.
BACKENDS = ("cuda", "mps", "rocm", "cpu")


class ManifestError(ValueError):
    """Raised when a manifest file can't be read or understood."""


def normalize_package_name(name: str) -> str:
    """Normalize a distribution name per PEP 503.

    "Scikit_Learn", "scikit.learn" and "scikit-learn" all become
    "scikit-learn", so the same package matches across environments.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


# --- schema ---------------------------------------------------------------


@dataclass
class Tool:
    name: str = "reprospec"
    version: str = ""


@dataclass
class OSInfo:
    name: str = ""  # "macOS", "Ubuntu", ...
    version: str = ""  # "15.1", "24.04", ...
    kernel: str = ""  # Darwin or Linux kernel release


@dataclass
class CPU:
    model: str = ""  # "Apple M3 Pro", "AMD EPYC 7742 64-Core Processor"
    physical_cores: int = 0
    logical_cores: int = 0


@dataclass
class Libc:
    name: str = ""  # "glibc" on most Linux; empty on macOS
    version: str = ""


@dataclass
class Host:
    os: OSInfo = field(default_factory=OSInfo)
    arch: str = ""  # hardware architecture: "arm64", "x86_64"
    cpu: CPU = field(default_factory=CPU)
    libc: Libc = field(default_factory=Libc)


@dataclass
class Device:
    name: str = ""
    memory_mb: int = 0
    # CUDA only, e.g. "8.0" for A100, "8.9" for RTX 4090. Empty elsewhere.
    compute_capability: str = ""


@dataclass
class Accelerator:
    backend: str = "cpu"  # one of BACKENDS
    devices: list[Device] = field(default_factory=list)
    # Backend-specific versions. CUDA: driver, cuda, cudnn, MPS: macos, metal
    versions: dict[str, str] = field(default_factory=dict)


@dataclass
class Package:
    name: str
    version: str

    def __post_init__(self) -> None:
        self.name = normalize_package_name(self.name)


@dataclass
class Python:
    executable: str = ""
    version: str = ""
    implementation: str = ""  # "CPython", "PyPy"
    # The architecture the interpreter runs as. On Apple Silicon, "x86_64"
    # here while host.arch is "arm64" means Python is running under Rosetta.
    arch: str = ""
    packages: list[Package] = field(default_factory=list)


@dataclass
class Framework:
    """A numerically relevant library: torch, tensorflow, jax, numpy, ..."""

    version: str = ""
    # How the library was build: CUDA it was compiled against, BLAS it links.
    build: dict[str, str] = field(default_factory=dict)
    # Runtime settings that affect determinism: cudnn_benchmark, tf32, ...
    determinism: dict[str, str] = field(default_factory=dict)


@dataclass
class Manifest:
    schema_version: str = SCHEMA_VERSION
    captured_at: str = ""  # ISO 8601, UTC
    tool: Tool = field(default_factory=Tool)
    host: Host = field(default_factory=Host)
    accelerator: Accelerator = field(default_factory=Accelerator)
    python: Python = field(default_factory=Python)
    frameworks: dict[str, Framework] = field(default_factory=dict)
    # Only environment variables that can change numerical results.
    env: dict[str, str] = field(default_factory=dict)


# --- helpers --------------------------------------------------------------


def _check_version(version: Any) -> None:
    if not isinstance(version, str) or not version:
        raise ManifestError("missing schema_version")
    major = version.split(".")[0]
    supported = SCHEMA_VERSION.split(".")[0]
    if not major.isdigit():
        raise ManifestError(f"invalid schema_version {version!r}")
    if int(major) > int(supported):
        raise ManifestError(
            f"schema_version {version} is newer than this reprospec supports "
            f"({SCHEMA_VERSION}); upgrade reprospec to read it"
        )
