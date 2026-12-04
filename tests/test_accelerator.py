from __future__ import annotations

import json
import sys

import pytest

from reprospec.manifest import CPU, Framework, Host, OSInfo
from reprospec.probes.accelerator import probe_accelerator
from reprospec.probes.host import probe_host
from reprospec.probes.system import System

from .fakes import FakeSystem

# --- macOS ----------------------------------------------------------------------

MAC_HOST = Host(os=OSInfo(name="macOS", version="27.0.1"), arch="arm64", cpu=CPU(model="Apple M1"))
SIXTEEN_GB = str(16 * 1024**3)

# Real `system_profiler SPDisplaysDataType -json` output from an M1 MacBook Air
# on macOS 27, with the display's identifying details removed. Note that
# "_name" is an internal key ("kHW_AppleM1Item"), not the GPU's name: the
# probe must read "sppci_model".
M1_PROFILE = {
    "SPDisplaysDataType": [
        {
            "_name": "kHW_AppleM1Item",
            "spdisplays_mtlgpufamilysupport": "spdisplays_metal4",
            "spdisplays_ndrvs": [
                {
                    "_name": "Color LCD",
                    "_spdisplays_pixels": "2880 x 1800",
                    "spdisplays_connection_type": "spdisplays_internal",
                    "spdisplays_main": "spdisplays_yes",
                }
            ],
            "spdisplays_vendor": "sppci_vendor_Apple",
            "sppci_bus": "spdisplays_builtin",
            "sppci_cores": "7",
            "sppci_device_type": "spdisplays_gpu",
            "sppci_model": "Apple M1",
        }
    ]
}

# An Intel MacBook Pro with a discrete AMD GPU and integrated Intel graphics.
INTEL_PROFILE = {
    "SPDisplaysDataType": [
        {
            "_name": "Intel UHD Graphics 630",
            "sppci_model": "Intel UHD Graphics 630",
            "spdisplays_vendor": "Intel",
            "spdisplays_vram_shared": "1536 MB",
            "spdisplays_mtlgpufamilysupport": "spdisplays_metal3",
        },
        {
            "_name": "AMD Radeon Pro 5500M",
            "sppci_model": "AMD Radeon Pro 5500M",
            "spdisplays_vendor": "sppci_vendor_amd",
            "spdisplays_vram": "4 GB",
            "spdisplays_mtlgpufamilysupport": "spdisplays_metal3",
        },
    ]
}


def _mac(profile: dict | None) -> FakeSystem:
    commands = {("sysctl", "-n", "hw.memsize"): SIXTEEN_GB}
    if profile is not None:
        commands[("system_profiler", "SPDisplaysDataType", "-json")] = json.dumps(profile)
    return FakeSystem("darwin", commands=commands)


def test_apple_silicon():
    acc = probe_accelerator(MAC_HOST, system=_mac(M1_PROFILE))
    assert acc.backend == "mps"
    assert [(d.name, d.memory_mb, d.compute_capability) for d in acc.devices] == [
        ("Apple M1", 16384, "")
    ]
    assert acc.versions == {"macos": "27.0.1", "metal": "4"}


def test_apple_silicon_without_system_profiler_uses_chip_name():
    acc = probe_accelerator(MAC_HOST, system=_mac(None))
    assert acc.backend == "mps"
    assert acc.devices[0].name == "Apple M1"
    assert acc.devices[0].memory_mb == 16384
    assert acc.versions == {"macos": "27.0.1"}  # Metal version unknown


def test_intel_mac_with_amd_gpu():
    host = Host(os=OSInfo(name="macOS", version="15.1"), arch="x86_64")
    acc = probe_accelerator(host, system=_mac(INTEL_PROFILE))
    assert acc.backend == "mps"
    assert {(d.name, d.memory_mb) for d in acc.devices} == {
        ("Intel UHD Graphics 630", 1536),
        ("AMD Radeon Pro 5500M", 4096),
    }


def test_intel_mac_without_metal_gpu_is_cpu():
    host = Host(os=OSInfo(name="macOS", version="10.13"), arch="x86_64")
    profile = {"SPDisplaysDataType": [{"_name": "Old GPU", "spdisplays_vram": "512 MB"}]}
    assert probe_accelerator(host, system=_mac(profile)).backend == "cpu"


def test_garbage_system_profiler_output_is_survivable():
    system = _mac(None)
    system._commands[("system_profiler", "SPDisplaysDataType", "-json")] = "not json"
    assert probe_accelerator(MAC_HOST, system=system).backend == "mps"


# --- NVIDIA -------------------------------------------------------------------------

QUERY = ("nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version")
OLD_QUERY = ("nvidia-smi", "--query-gpu=name,memory.total,driver_version")
FORMAT = ("--format=csv,noheader,nounits",)
LINUX_HOST = Host(os=OSInfo(name="Ubuntu", version="22.04"), arch="x86_64")

NVIDIA_HEADER = """\
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 12.4     |
+-----------------------------------------------------------------------------+
"""


def test_two_nvidia_gpus():
    system = FakeSystem(
        "linux",
        commands={
            QUERY + FORMAT: (
                "NVIDIA A100-SXM4-80GB, 81920, 8.0, 550.54.15\n"
                "NVIDIA A100-SXM4-80GB, 81920, 8.0, 550.54.15"
            ),
            ("nvidia-smi",): NVIDIA_HEADER,
            ("nvcc", "--version"): "Cuda compilation tools, release 12.4, V12.4.131",
        },
    )
    acc = probe_accelerator(LINUX_HOST, system=system)
    assert acc.backend == "cuda"
    assert len(acc.devices) == 2
    assert acc.devices[0].name == "NVIDIA A100-SXM4-80GB"
    assert acc.devices[0].memory_mb == 81920
    assert acc.devices[0].compute_capability == "8.0"
    assert acc.versions == {"driver": "550.54.15", "cuda": "12.4", "nvcc": "12.4"}


def test_old_nvidia_driver_without_compute_cap_field():
    system = FakeSystem(
        "linux",
        commands={OLD_QUERY + FORMAT: "Tesla V100-SXM2-16GB, 16160, 470.82.01"},
    )
    acc = probe_accelerator(LINUX_HOST, system=system)
    assert acc.backend == "cuda"
    assert acc.devices[0].compute_capability == ""
    assert acc.versions == {"driver": "470.82.01"}


def test_compute_cap_not_available():
    system = FakeSystem("linux", commands={QUERY + FORMAT: "Some GPU, 8192, [N/A], 535.0"})
    assert probe_accelerator(LINUX_HOST, system=system).devices[0].compute_capability == ""


def test_nvidia_smi_without_gpus_is_cpu():
    # Driver tools installed, but no GPU attached (e.g. a CPU-only cloud node).
    system = FakeSystem("linux", commands={QUERY + FORMAT: ""})
    assert probe_accelerator(LINUX_HOST, system=system).backend == "cpu"


# --- ROCm and CPU ---------------------------------------------------------------------


def test_rocm_detected_from_torch_build():
    frameworks = {"torch": Framework(version="2.5.1+rocm6.2", build={"hip": "6.2.41133"})}
    acc = probe_accelerator(LINUX_HOST, frameworks, system=FakeSystem("linux"))
    assert acc.backend == "rocm"
    assert acc.versions == {"hip": "6.2.41133"}


def test_cpu_torch_is_not_rocm():
    frameworks = {"torch": Framework(version="2.5.1", build={"hip": "none", "cuda": "none"})}
    assert probe_accelerator(LINUX_HOST, frameworks, system=FakeSystem("linux")).backend == "cpu"


def test_plain_linux_is_cpu():
    acc = probe_accelerator(LINUX_HOST, system=FakeSystem("linux"))
    assert acc.backend == "cpu"
    assert acc.devices == [] and acc.versions == {}


# --- the real machine -----------------------------------------------------------------


def test_real_machine_probe_is_sane():
    acc = probe_accelerator(probe_host(), system=System())
    assert acc.backend in ("cuda", "mps", "rocm", "cpu")
    if acc.backend in ("cuda", "mps"):
        assert acc.devices and all(d.name for d in acc.devices)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
def test_real_mac():
    host = probe_host()
    acc = probe_accelerator(host, system=System())
    if host.arch == "arm64":
        # CI's macOS runners are virtual machines, so the GPU may show up as a
        # paravirtual device rather than the real chip; only check the basics.
        assert acc.backend == "mps"
        assert acc.devices[0].memory_mb > 0
