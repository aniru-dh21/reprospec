#!/usr/bin/env python3
"""Introspect the *running* Python environment for reprospec.
 
This script is invoked by the reprospec CLI using the target interpreter (the
one whose environment we want to capture), so it must:
 
  * run on any reasonably modern Python 3 with only the standard library,
  * never crash — every optional probe degrades to a recorded absence,
  * print a single JSON object to stdout and nothing else.
 
It reports only the layers that must be read from inside Python: the resolved
package set, framework versions + determinism state, and the computation-
affecting environment variables. The native layers (OS, CPU, GPU, CUDA) are
gathered by the Go side and merged in.
"""

import json
import os
import sys
import platform


# Environment variables that can silently change numerical results. Kept in
# sync with capture.ComputationEnvVars on the Go side; this is the source of
# truth for the Python-visible ones.
COMPUTATION_ENV_VARS = [
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_LAUNCH_BLOCKING",
    "TF_DETERMINISTIC_OPS",
    "TF_CUDNN_DETERMINISTIC",
    "XLA_FLAGS",
    "NVIDIA_TF32_OVERRIDE",
]

def packages():
    """
    Return the resolved installed distributions, name+versions

    Uses importlib.metadata so it reflects what is actually importable, not
    what a requirements file declares.
    """
    out = []
    try:
        from importlib import metadata
    except Exception:
        return out
    for dist in metadata.distributions():
        try:
            name = dist.metadata["Name"]
            if name:
                out.append({"name": name, "version": dist.version or ""})
        except Exception:
            continue
    return out

def probe_torch():
    try:
        import torch
    except Exception:
        return None
    build, det = {}, {}

    def safe(fn, default=""):
        try:
            return fn()
        except Exception:
            return default

    build["cuda"] = safe(lambda: torch.version.cuda or "none")
    build["cudnn"] = safe(lambda: str(torch.backends.cudnn.version() or "none"))
    build["git_version"] = safe(lambda: getattr(torch.version, "git_version", ""))

    det["cuda_available"] = safe(lambda: str(torch.cuda.is_available()).lower())
    det["deterministic_algorithms"] = safe(
        lambda: str(torch.are_deterministic_algorithms_enabled()).lower()
    )
    det["tf32_matmul"] = safe(
        lambda: str(torch.backends.cuda.matmul.allow_tf32).lower()
    )
    det["tf32_cudnn"] = safe(lambda: str(torch.backends.cudnn.allow_tf32).lower())

    return {"version": safe(lambda: torch.__version__), "build": build, "determinism": det}

