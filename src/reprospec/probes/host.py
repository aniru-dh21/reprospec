"""Host probe: OS, hardware architecture, CPU, and C library.

Run directly to see what reprospec reads on this machine:

    python -m reprospec.probes.host
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from reprospec.manifest import CPU, Host, Libc, OSInfo
from reprospec.probes.system import System

# Different tools spell the same architecture differently. Normalize so a
# Linux ARM box and an Apple Silicon Mac both read as "arm64".
_ARCH_ALIASES = {
    "aarch64": "arm64",
    "arm64": "arm64",
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "x64": "x86_64",
}


def normalize_arch(machine: str) -> str:
    return _ARCH_ALIASES.get(machine.lower(), machine.lower())


def probe_host(system: System | None = None) -> Host:
    system = system or System()
    if system.platform == "darwin":
        return _macos(system)
    if system.platform.startswith("linux"):
        return _linux(system)
    # Unsupported platform: record what the standard library can tell us.
    return Host(
        os=OSInfo(name=system.platform, kernel=system.release()),
        arch=normalize_arch(system.machine()),
        cpu=CPU(logical_cores=system.cpu_count()),
    )


# --- macOS ------------------------------------------------------------------


def _macos(system: System) -> Host:
    arm_hardware = _sysctl(system, "hw.optional.arm64") == "1"
    # Under Rosetta, uname reports x86_64 even on Apple Silicon. The
    # hw.optional.arm64 flag reports the real hardware either way.
    arch = "arm64" if arm_hardware else normalize_arch(system.machine())

    version = system.run("sw_vers", "-productVersion") or ""
    if not version or version == "10.16":
        # Pythons built against old SDKs report macOS 11+ as "10.16" via
        # platform.mac_ver(); sw_vers is the reliable source, this is a fallback.
        version = version or system.mac_ver()

    return Host(
        os=OSInfo(name="macOS", version=version, kernel=system.release()),
        arch=arch,
        cpu=CPU(
            model=_mac_cpu_model(system, arm_hardware),
            physical_cores=_int(_sysctl(system, "hw.physicalcpu")),
            logical_cores=_int(_sysctl(system, "hw.logicalcpu")) or system.cpu_count(),
        ),
        libc=Libc(),  # macOS has no separately versioned libc to record
    )


def _mac_cpu_model(system: System, arm_hardware: bool) -> str:
    if arm_hardware:
        # A process under Rosetta sees a virtual CPU ("VirtualApple ...").
        # Asking natively through `arch -arm64` returns the real chip name.
        native = system.run("arch", "-arm64", "sysctl", "-n", "machdep.cpu.brand_string")
        if native and not native.startswith("VirtualApple"):
            return native
    model = _sysctl(system, "machdep.cpu.brand_string") or ""
    if model.startswith("VirtualApple"):
        return "Apple Silicon (model hidden by Rosetta)"
    return model


def _sysctl(system: System, name: str) -> str | None:
    return system.run("sysctl", "-n", name)


# --- Linux ------------------------------------------------------------------


def _linux(system: System) -> Host:
    name, version = _os_release(system)
    return Host(
        os=OSInfo(name=name, version=version, kernel=system.release()),
        arch=normalize_arch(system.machine()),
        cpu=CPU(
            model=_linux_cpu_model(system),
            physical_cores=_linux_physical_cores(system),
            logical_cores=system.cpu_count(),
        ),
        libc=_linux_libc(system),
    )


def _os_release(system: System) -> tuple[str, str]:
    text = system.read_text("/etc/os-release") or system.read_text("/usr/lib/os-release")
    if not text:
        return "Linux", ""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            fields[key.strip()] = value.strip().strip('"').strip("'")
    return fields.get("NAME", "Linux"), fields.get("VERSION_ID", "")


def _linux_cpu_model(system: System) -> str:
    cpuinfo = system.read_text("/proc/cpuinfo") or ""
    for key in ("model name", "Model", "cpu model"):
        match = re.search(rf"^{re.escape(key)}\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if match:
            return match.group(1).strip()
    # Many ARM servers don't put a model name in /proc/cpuinfo; lscpu does.
    lscpu = system.run("lscpu") or ""
    match = re.search(r"^Model name:\s*(.+)$", lscpu, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _linux_physical_cores(system: System) -> int:
    """Count distinct (package, core) pairs from the kernel's CPU topology."""
    base = "/sys/devices/system/cpu"
    cores: set[tuple[str, str]] = set()
    for entry in system.listdir(base):
        if not re.fullmatch(r"cpu\d+", entry):
            continue
        core = system.read_text(f"{base}/{entry}/topology/core_id")
        package = system.read_text(f"{base}/{entry}/topology/physical_package_id")
        if core is not None:
            cores.add(((package or "0").strip(), core.strip()))
    return len(cores) or system.cpu_count()


def _linux_libc(system: System) -> Libc:
    gnu = system.confstr("CS_GNU_LIBC_VERSION")  # e.g. "glibc 2.39"
    if gnu:
        name, _, version = gnu.partition(" ")
        return Libc(name=name, version=version)
    for directory in ("/lib", "/usr/lib"):
        if any(e.startswith("ld-musl-") for e in system.listdir(directory)):
            return Libc(name="musl")
    return Libc()


# --- helpers ----------------------------------------------------------------


def _int(value: str | None) -> int:
    try:
        return int(value or "")
    except ValueError:
        return 0


if __name__ == "__main__":
    print(json.dumps(asdict(probe_host()), indent=2))
