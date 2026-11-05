import re
import sys

import pytest

from reprospec.probes.host import normalize_arch, probe_host
from reprospec.probes.system import System

from .fakes import FakeSystem

# --- macOS ------------------------------------------------------------------


def _mac(**overrides) -> FakeSystem:
    """An M3 Pro MacBook running native arm64 Python."""
    commands = {
        ("sw_vers", "-productVersion"): "15.1",
        ("sysctl", "-n", "hw.optional.arm64"): "1",
        ("sysctl", "-n", "hw.physicalcpu"): "12",
        ("sysctl", "-n", "hw.logicalcpu"): "12",
        ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M3 Pro",
        ("arch", "-arm64", "sysctl", "-n", "machdep.cpu.brand_string"): "Apple M3 Pro",
    }
    commands.update(overrides.pop("commands", {}))
    kwargs = dict(machine="arm64", release="24.1.0", mac_ver="15.1", cpu_count=12)
    kwargs.update(overrides)
    return FakeSystem("darwin", commands=commands, **kwargs)


def test_mac_apple_silicon_native():
    host = probe_host(_mac())
    assert host.os.name == "macOS"
    assert host.os.version == "15.1"
    assert host.os.kernel == "24.1.0"
    assert host.arch == "arm64"
    assert host.cpu.model == "Apple M3 Pro"
    assert host.cpu.physical_cores == 12
    assert host.cpu.logical_cores == 12
    assert host.libc.name == "" and host.libc.version == ""


def test_mac_under_rosetta_still_reports_real_hardware():
    """Under Rosetta, uname says x86_64 and the CPU reads as VirtualApple."""
    system = _mac(
        machine="x86_64",
        commands={("sysctl", "-n", "machdep.cpu.brand_string"): "VirtualApple @ 2.50GHz processor"},
    )
    host = probe_host(system)
    assert host.arch == "arm64"
    assert host.cpu.model == "Apple M3 Pro"  # from the native `arch -arm64` call


def test_mac_rosetta_without_arch_command_hides_model_honestly():
    system = _mac(
        machine="x86_64",
        commands={("sysctl", "-n", "machdep.cpu.brand_string"): "VirtualApple @ 2.50GHz processor"},
    )
    system._commands.pop(("arch", "-arm64", "sysctl", "-n", "machdep.cpu.brand_string"))
    host = probe_host(system)
    assert host.arch == "arm64"
    assert host.cpu.model == "Apple Silicon (model hidden by Rosetta)"


def test_intel_mac():
    system = FakeSystem(
        "darwin",
        machine="x86_64",
        release="23.6.0",
        cpu_count=16,
        commands={
            ("sw_vers", "-productVersion"): "14.7",
            # hw.optional.arm64 doesn't exist on Intel Macs, so sysctl fails.
            ("sysctl", "-n", "hw.physicalcpu"): "8",
            ("sysctl", "-n", "hw.logicalcpu"): "16",
            ("sysctl", "-n", "machdep.cpu.brand_string"): "Intel(R) Core(TM) i9-9980HK CPU",
        },
    )
    host = probe_host(system)
    assert host.arch == "x86_64"
    assert host.cpu.model == "Intel(R) Core(TM) i9-9980HK CPU"
    assert host.cpu.physical_cores == 8
    # Never asks for a native arm64 view on Intel hardware.
    assert not any(call[0] == "arch" for call in system.calls)


def test_mac_without_sw_vers_falls_back_to_mac_ver():
    system = _mac(mac_ver="15.1")
    system._commands.pop(("sw_vers", "-productVersion"))
    assert probe_host(system).os.version == "15.1"


def test_mac_logical_cores_fall_back_to_cpu_count():
    system = _mac(cpu_count=10)
    system._commands.pop(("sysctl", "-n", "hw.logicalcpu"))
    assert probe_host(system).cpu.logical_cores == 10


# --- Linux ------------------------------------------------------------------

UBUNTU_OS_RELEASE = """\
PRETTY_NAME="Ubuntu 24.04.1 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
ID=ubuntu
"""


def _topology(cpus: list[tuple[int, int, int]]) -> dict[str, str]:
    """Build /sys topology files from (cpu, package, core) triples."""
    files = {}
    for cpu, package, core in cpus:
        base = f"/sys/devices/system/cpu/cpu{cpu}/topology"
        files[f"{base}/core_id"] = f"{core}\n"
        files[f"{base}/physical_package_id"] = f"{package}\n"
    # Non-CPU entries that must be ignored.
    files["/sys/devices/system/cpu/cpufreq/policy0"] = ""
    files["/sys/devices/system/cpu/online"] = "0-3\n"
    return files


def test_linux_x86_with_hyperthreading():
    # 2 physical cores, 2 threads each.
    files = {"/etc/os-release": UBUNTU_OS_RELEASE}
    files["/proc/cpuinfo"] = "processor\t: 0\nmodel name\t: AMD EPYC 7742 64-Core Processor\n"
    files.update(_topology([(0, 0, 0), (1, 0, 1), (2, 0, 0), (3, 0, 1)]))
    system = FakeSystem(
        "linux",
        machine="x86_64",
        release="6.8.0-31-generic",
        cpu_count=4,
        files=files,
        confstr={"CS_GNU_LIBC_VERSION": "glibc 2.39"},
    )
    host = probe_host(system)
    assert host.os.name == "Ubuntu"
    assert host.os.version == "24.04"
    assert host.os.kernel == "6.8.0-31-generic"
    assert host.arch == "x86_64"
    assert host.cpu.model == "AMD EPYC 7742 64-Core Processor"
    assert host.cpu.physical_cores == 2
    assert host.cpu.logical_cores == 4
    assert (host.libc.name, host.libc.version) == ("glibc", "2.39")


def test_linux_multi_socket_counts_cores_per_package():
    files = _topology([(0, 0, 0), (1, 1, 0)])  # same core id, different sockets
    system = FakeSystem("linux", machine="x86_64", cpu_count=2, files=files)
    assert probe_host(system).cpu.physical_cores == 2


def test_linux_arm_reads_model_from_lscpu_and_normalizes_arch():
    system = FakeSystem(
        "linux",
        machine="aarch64",
        cpu_count=4,
        files={"/proc/cpuinfo": "processor\t: 0\nBogoMIPS\t: 50.00\n"},
        commands={("lscpu",): "Architecture: aarch64\nModel name:  Neoverse-V1\n"},
    )
    host = probe_host(system)
    assert host.arch == "arm64"
    assert host.cpu.model == "Neoverse-V1"


def test_linux_musl_detected():
    system = FakeSystem(
        "linux",
        machine="x86_64",
        files={"/lib/ld-musl-x86_64.so.1": ""},
    )
    assert probe_host(system).libc.name == "musl"


def test_linux_with_almost_nothing_available():
    """A stripped-down container: no os-release, no topology, no glibc."""
    host = probe_host(FakeSystem("linux", machine="x86_64", cpu_count=8))
    assert host.os.name == "Linux"
    assert host.os.version == ""
    assert host.cpu.model == ""
    assert host.cpu.physical_cores == 8  # falls back to the logical count
    assert host.libc.name == ""


def test_linux_os_release_fallback_path():
    system = FakeSystem(
        "linux", files={"/usr/lib/os-release": 'NAME="Fedora Linux"\nVERSION_ID=41\n'}
    )
    host = probe_host(system)
    assert (host.os.name, host.os.version) == ("Fedora Linux", "41")


def test_unsupported_platform_still_returns_something():
    host = probe_host(FakeSystem("win32", machine="AMD64", release="11", cpu_count=8))
    assert host.os.name == "win32"
    assert host.arch == "x86_64"
    assert host.cpu.logical_cores == 8


@pytest.mark.parametrize(
    "raw, expected",
    [("aarch64", "arm64"), ("arm64", "arm64"), ("AMD64", "x86_64"), ("x86_64", "x86_64")],
)
def test_normalize_arch(raw, expected):
    assert normalize_arch(raw) == expected


# --- the real machine ---------------------------------------------------------
# These run against whatever machine runs the tests. In CI that includes the
# macos-latest runner, so the macOS probe is checked on real Apple hardware.


def test_real_machine_probe_is_sane():
    host = probe_host(System())
    assert host.os.name
    assert host.os.kernel
    assert host.arch in ("arm64", "x86_64")
    assert host.cpu.logical_cores > 0
    assert 0 < host.cpu.physical_cores <= host.cpu.logical_cores


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_real_mac():
    host = probe_host(System())
    assert host.os.name == "macOS"
    assert re.fullmatch(r"\d+(\.\d+)+", host.os.version), host.os.version
    assert host.os.version != "10.16"
    assert host.cpu.model and not host.cpu.model.startswith("VirtualApple")
    assert host.libc.name == ""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
def test_real_linux():
    host = probe_host(System())
    assert host.libc.name in ("glibc", "musl")
