"""Accelerator probe: which GPU backend this machine has, and its details.

`backend` describes the hardware, not whether a framework can use it. Whether
PyTorch can actually use the GPU is recorded separately, under the torch
framework (mps_available, cuda_available). Keeping the two apart lets later
checks say things like "Apple GPU present, but PyTorch isn't using it".

Run directly to see what reprospec reads on this machine:

    python -m reprospec.probes.accelerator
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from reprospec.manifest import Accelerator, Device, Framework, Host
from reprospec.probes.system import System

_NVIDIA_FORMAT = "--format=csv,noheader,nounits"
_MIB = 1024 * 1024


def probe_accelerator(
    host: Host,
    frameworks: dict[str, Framework] | None = None,
    system: System | None = None,
) -> Accelerator:
    """Detect the accelerator. `host` comes from probe_host; `frameworks`
    from probe_python_env (used to spot ROCm builds of PyTorch)."""
    system = system or System()
    frameworks = frameworks or {}
    if system.platform == "darwin":
        return _apple(system, host)
    return _nvidia(system) or _rocm(frameworks) or Accelerator(backend="cpu")


# --- Apple (Metal / MPS) ------------------------------------------------------


def _apple(system: System, host: Host) -> Accelerator:
    unified_mb = _int(system.run("sysctl", "-n", "hw.memsize")) // _MIB
    report = _json(system.run("system_profiler", "SPDisplaysDataType", "-json", timeout=30))
    gpus = report.get("SPDisplaysDataType") if isinstance(report, dict) else None

    devices: list[Device] = []
    metal = 0
    for gpu in gpus if isinstance(gpus, list) else []:
        if not isinstance(gpu, dict):
            continue
        # e.g. "spdisplays_metal3". A GPU without Metal support can't run MPS.
        family = str(gpu.get("spdisplays_mtlgpufamilysupport") or "").lower()
        match = re.search(r"metal(\d+)", family)
        if not match:
            continue
        metal = max(metal, int(match.group(1)))
        name = str(gpu.get("sppci_model") or gpu.get("_name") or "")
        if "apple" in str(gpu.get("spdisplays_vendor") or "").lower() or name.startswith("Apple"):
            memory = unified_mb  # Apple Silicon GPUs share the Mac's memory
        else:
            memory = _vram_mb(gpu.get("spdisplays_vram") or gpu.get("spdisplays_vram_shared"))
        devices.append(Device(name=name, memory_mb=memory))

    if not devices and host.arch == "arm64":
        # system_profiler failed, but every Apple Silicon Mac has a Metal GPU.
        devices = [Device(name=host.cpu.model, memory_mb=unified_mb)]
    if not devices:
        return Accelerator(backend="cpu")

    versions = {"macos": host.os.version}
    if metal:
        versions["metal"] = str(metal)
    return Accelerator(backend="mps", devices=devices, versions=versions)


def _vram_mb(value: object) -> int:
    """Parse system_profiler's "4 GB" / "1536 MB" style sizes."""
    match = re.match(r"\s*(\d+(?:\.\d+)?)\s*([GM])B", str(value or ""), re.IGNORECASE)
    if not match:
        return 0
    amount = float(match.group(1))
    return int(amount * 1024) if match.group(2).upper() == "G" else int(amount)


# --- NVIDIA (CUDA) ----------------------------------------------------------------


def _nvidia(system: System) -> Accelerator | None:
    fields = ["name", "memory.total", "compute_cap", "driver_version"]
    out = system.run("nvidia-smi", f"--query-gpu={','.join(fields)}", _NVIDIA_FORMAT, timeout=15)
    if out is None:
        # Drivers older than ~510 don't know the compute_cap field.
        fields.remove("compute_cap")
        out = system.run(
            "nvidia-smi", f"--query-gpu={','.join(fields)}", _NVIDIA_FORMAT, timeout=15
        )
    if not out:
        return None

    devices: list[Device] = []
    driver = ""
    for line in out.splitlines():
        # Split from the right: only the name could ever contain a comma.
        parts = [p.strip() for p in line.rsplit(",", len(fields) - 1)]
        if len(parts) != len(fields):
            continue
        row = dict(zip(fields, parts))
        capability = row.get("compute_cap", "")
        devices.append(
            Device(
                name=row["name"],
                memory_mb=_int(row["memory.total"]),
                compute_capability="" if "N/A" in capability else capability,
            )
        )
        driver = driver or row["driver_version"]
    if not devices:
        return None

    versions = {"driver": driver}
    # The highest CUDA version this driver supports (the header of nvidia-smi).
    match = re.search(r"CUDA Version:\s*([0-9.]+)", system.run("nvidia-smi", timeout=15) or "")
    if match:
        versions["cuda"] = match.group(1)
    # A system CUDA toolkit, if one is installed. PyTorch wheels bundle their
    # own runtime (recorded under torch.build.cuda), so this is often absent.
    match = re.search(r"release\s+([0-9.]+)", system.run("nvcc", "--version") or "")
    if match:
        versions["nvcc"] = match.group(1)
    return Accelerator(backend="cuda", devices=devices, versions=versions)


# --- AMD (ROCm) ---------------------------------------------------------------------


def _rocm(frameworks: dict[str, Framework]) -> Accelerator | None:
    torch = frameworks.get("torch")
    hip = torch.build.get("hip", "none") if torch else "none"
    if hip in ("", "none"):
        return None
    # Device details for ROCm aren't read yet; the HIP version is.
    return Accelerator(backend="rocm", versions={"hip": hip})


# --- helpers ------------------------------------------------------------------------


def _int(value: str | None) -> int:
    try:
        return int(float(value or ""))
    except ValueError:
        return 0


def _json(text: str | None) -> object:
    try:
        return json.loads(text or "")
    except ValueError:
        return None


if __name__ == "__main__":
    from reprospec.probes.host import probe_host
    from reprospec.probes.python_env import default_python, probe_python_env

    frameworks = probe_python_env(default_python()).frameworks
    print(json.dumps(asdict(probe_accelerator(probe_host(), frameworks)), indent=2))
