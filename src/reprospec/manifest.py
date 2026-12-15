"""The manifest: reprospec's data contract.

A manifest is a JSON snapshot of an ML environment. `capture` writes one,
`diff` compares two, and `doctor` checks one. Because people commit manifests
to git and read them by hand, the file format follows three rules:

1. Field order is fixed (the order of the dataclass fields below).
2. Lists and maps are sorted, so the same environment always produces a
   byte-identical file.
3. The file carries a schema version. Readers reject newer major versions and
   ignore unknown fields, so minor additions stay backward compatible.

Only the standard library is used, and the code supports Python 3.9.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# "MAJOR.MINOR". Bump MINOR for added optional fields (old readers can still
# load the file). Bump MAJOR for anything that changes or removes a field.
SCHEMA_VERSION = "1.1"  # 1.1 added the optional "run" section

# Accelerator backends reprospec knows about.
BACKENDS = ("cuda", "mps", "rocm", "cpu")


class ManifestError(ValueError):
    """Raised when a manifest file can't be read or understood."""


# Control characters (except newline and tab) mapped to "?". Manifests are
# shared files, so a crafted one could otherwise hide terminal escape codes in
# a value and rewrite what a report shows.
_CONTROL = {c: "?" for c in [*range(0x00, 0x09), *range(0x0B, 0x20), 0x7F, *range(0x80, 0xA0)]}


def printable(text: str) -> str:
    """Make text from a manifest safe to print to a terminal."""
    return text.translate(_CONTROL)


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
    # Backend-specific versions. CUDA: driver, cuda, cudnn. MPS: macos, metal.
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
    # How the library was built: CUDA it was compiled against, BLAS it links.
    build: dict[str, str] = field(default_factory=dict)
    # Runtime settings that affect determinism: cudnn_benchmark, tf32, ...
    determinism: dict[str, str] = field(default_factory=dict)


@dataclass
class Run:
    """Facts only a running script knows. Present only in records made with
    reprospec.record(); a plain `capture` leaves it empty and omits it."""

    mode: str = ""  # "runtime" for reprospec.record()
    script: str = ""  # the script that called record(), home folder as ~
    git_commit: str = ""
    git_dirty: str = ""  # "true" if the working tree had uncommitted changes
    # Seeds: "seed" is the one given to seed_everything() or record(seed=...);
    # "torch" is torch.initial_seed() if PyTorch was imported.
    seeds: dict[str, str] = field(default_factory=dict)
    data: dict[str, str] = field(default_factory=dict)  # path -> sha256
    # Installed frameworks the script never imported, so their settings
    # weren't inspected (importing them just to look would be costly).
    not_imported: list[str] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)  # free-form, from the user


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
    run: Run = field(default_factory=Run)

    # --- serialization ----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict in canonical (sorted, stable) form."""
        data = asdict(self)
        data["accelerator"]["devices"].sort(
            key=lambda d: (d["name"], d["compute_capability"], d["memory_mb"])
        )
        data["accelerator"]["versions"] = _sorted(data["accelerator"]["versions"])
        data["python"]["packages"].sort(key=lambda p: (p["name"], p["version"]))
        data["frameworks"] = {
            name: {
                "version": fw["version"],
                "build": _sorted(fw["build"]),
                "determinism": _sorted(fw["determinism"]),
            }
            for name, fw in sorted(data["frameworks"].items())
        }
        data["env"] = _sorted(data["env"])
        if self.run == Run():
            del data["run"]  # plain captures stay exactly as they were
        else:
            run = data["run"]
            for key in ("seeds", "data", "notes"):
                run[key] = _sorted(run[key])
            run["not_imported"] = sorted(run["not_imported"])
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Manifest:
        if not isinstance(data, dict):
            raise ManifestError("manifest must be a JSON object")
        _check_version(data.get("schema_version"))

        host = _obj(data, "host")
        acc = _obj(data, "accelerator")
        py = _obj(data, "python")

        backend = _str(acc, "backend") or "cpu"
        if backend not in BACKENDS:
            raise ManifestError(
                f"unknown accelerator backend {backend!r} (expected one of {', '.join(BACKENDS)})"
            )

        return cls(
            schema_version=_str(data, "schema_version"),
            captured_at=_str(data, "captured_at"),
            tool=Tool(**_fields(_obj(data, "tool"), Tool)),
            host=Host(
                os=OSInfo(**_fields(_obj(host, "os"), OSInfo)),
                arch=_str(host, "arch"),
                cpu=CPU(**_fields(_obj(host, "cpu"), CPU)),
                libc=Libc(**_fields(_obj(host, "libc"), Libc)),
            ),
            accelerator=Accelerator(
                backend=backend,
                devices=[Device(**_fields(d, Device)) for d in _list(acc, "devices")],
                versions=_str_map(acc, "versions"),
            ),
            python=Python(
                executable=_str(py, "executable"),
                version=_str(py, "version"),
                implementation=_str(py, "implementation"),
                arch=_str(py, "arch"),
                packages=[
                    Package(name=_str(p, "name"), version=_str(p, "version"))
                    for p in _list(py, "packages")
                ],
            ),
            frameworks={
                name: Framework(
                    version=_str(fw, "version"),
                    build=_str_map(fw, "build"),
                    determinism=_str_map(fw, "determinism"),
                )
                for name, fw in _obj(data, "frameworks").items()
            },
            env=_str_map(data, "env"),
            run=_run(_obj(data, "run")),
        )

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ManifestError(f"not valid JSON: {e}") from e
        return cls.from_dict(data)

    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as e:
            raise ManifestError(f"{path}: {e.strerror or e}") from e
        try:
            return cls.from_json(text)
        except ManifestError as e:
            raise ManifestError(f"{path}: {e}") from e

    # --- convenience ------------------------------------------------------

    @property
    def is_runtime(self) -> bool:
        """True for records made inside a running script with record()."""
        return self.run.mode == "runtime"

    def inspected(self, framework: str) -> bool:
        """False for a framework the script never imported (runtime records)."""
        return framework in self.frameworks and framework not in self.run.not_imported

    def package_versions(self) -> dict[str, str]:
        """Map of normalized package name to version."""
        return {p.name: p.version for p in self.python.packages}

    @property
    def is_rosetta(self) -> bool | None:
        """True if an x86_64 Python runs on an arm64 Mac. None if unknown."""
        if self.host.os.name != "macOS" or not self.host.arch or not self.python.arch:
            return None
        return self.host.arch == "arm64" and self.python.arch == "x86_64"


# --- helpers --------------------------------------------------------------


def _run(data: dict[str, Any]) -> Run:
    not_imported = _list(data, "not_imported")
    return Run(
        mode=_str(data, "mode"),
        script=_str(data, "script"),
        git_commit=_str(data, "git_commit"),
        git_dirty=_str(data, "git_dirty"),
        seeds=_str_map(data, "seeds"),
        data=_str_map(data, "data"),
        not_imported=[str(name) for name in not_imported],
        notes=_str_map(data, "notes"),
    )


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


def _sorted(d: dict[str, Any]) -> dict[str, Any]:
    return dict(sorted(d.items()))


def _obj(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key) or {}
    if not isinstance(value, dict):
        raise ManifestError(f"{key!r} must be an object")
    return value


def _list(data: dict[str, Any], key: str) -> list[Any]:
    value = data.get(key) or []
    if not isinstance(value, list):
        raise ManifestError(f"{key!r} must be a list")
    return value


def _str(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    return "" if value is None else str(value)


def _str_map(data: dict[str, Any], key: str) -> dict[str, str]:
    return {str(k): "" if v is None else str(v) for k, v in _obj(data, key).items()}


def _fields(data: dict[str, Any], cls: type) -> dict[str, Any]:
    """Keep only keys the dataclass knows, so newer files with extra fields
    still load."""
    known = cls.__dataclass_fields__  # type: ignore[attr-defined]
    out: dict[str, Any] = {}
    for key, value in data.items():
        if key not in known:
            continue
        if known[key].type in ("int", int):
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ManifestError(f"{key!r} must be an integer") from None
        elif value is None:
            value = ""
        else:
            value = str(value)
        out[key] = value
    return out
