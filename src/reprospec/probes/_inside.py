"""Runs INSIDE the target Python environment. Standard library only.

reprospec doesn't need to be installed in the environment it inspects. It
reads this file and runs it with the target interpreter:

    <python> -c <this source> base        # interpreter, packages, env vars
    <python> -c <this source> <framework> # one framework: numpy, torch, ...

Each framework runs in its own process, so a framework that hangs or crashes
on import costs only its own details. The result is printed as one line that
starts with MARKER, so anything a library prints on import is ignored.

Keep this file compatible with Python 3.8 and free of third-party imports:
it has to work in whatever environment the user points reprospec at.
"""

import json
import os
import platform
import sys

MARKER = "__REPROSPEC__"

# Environment variables that can change numerical results.
COMPUTATION_ENV_VARS = (
    # Python
    "PYTHONHASHSEED",
    # Thread counts for the math libraries (results can depend on them)
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",  # Apple Accelerate
    "MKL_CBWR",  # MKL's reproducibility mode
    # CUDA
    "CUBLAS_WORKSPACE_CONFIG",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_LAUNCH_BLOCKING",
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
    # Apple MPS
    "PYTORCH_ENABLE_MPS_FALLBACK",
    # TensorFlow
    "TF_DETERMINISTIC_OPS",
    "TF_CUDNN_DETERMINISTIC",
    "TF_ENABLE_ONEDNN_OPTS",
    # JAX / XLA
    "XLA_FLAGS",
    "JAX_ENABLE_X64",
    "JAX_DEFAULT_MATMUL_PRECISION",
)

# Must match reprospec.probes.host._ARCH_ALIASES (a test checks this).
ARCH_ALIASES = {
    "aarch64": "arm64",
    "arm64": "arm64",
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "x64": "x86_64",
}


def text(value):
    """Manifest values are strings. Booleans become "true"/"false"."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def attempt(fn):
    """Call fn(); return None if it raises anything at all."""
    try:
        return fn()
    except Exception:
        return None


def put(target, key, fn):
    """Set target[key] = text(fn()) unless fn raises."""
    try:
        target[key] = text(fn())
    except Exception:
        pass


# --- base: interpreter, packages, environment --------------------------------


def probe_base():
    machine = platform.machine()
    return {
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            # Under Rosetta on Apple Silicon this is "x86_64".
            "arch": ARCH_ALIASES.get(machine.lower(), machine.lower()),
            "packages": packages(),
        },
        "env": {k: os.environ[k] for k in COMPUTATION_ENV_VARS if k in os.environ},
    }


def packages():
    try:
        from importlib import metadata
    except ImportError:
        return []
    seen = set()
    out = []
    # distributions() follows sys.path order, so the first copy of a package
    # is the one `import` would use. Later duplicates are shadowed; skip them.
    for dist in metadata.distributions():
        try:
            name = dist.metadata["Name"]
        except Exception:
            name = None
        if not name:
            continue
        key = name.lower().replace("_", "-").replace(".", "-")
        if key in seen:
            continue
        seen.add(key)
        out.append({"name": name, "version": dist.version or ""})
    return out


# --- frameworks ---------------------------------------------------------------


def probe_numpy():
    import numpy as np

    build = {}
    config = attempt(lambda: np.show_config(mode="dicts"))  # NumPy 1.26+
    if isinstance(config, dict):
        deps = config.get("Build Dependencies", {})
        for lib in ("blas", "lapack"):
            info = deps.get(lib) or {}
            if info.get("name"):
                build[lib] = str(info["name"]).lower()
            # Accelerate reports its version as the literal string "unknown".
            version = str(info.get("version") or "")
            if version and version.lower() != "unknown":
                build[lib + "_version"] = version
        simd = (config.get("SIMD Extensions") or {}).get("found")
        if simd:
            build["simd"] = ",".join(sorted(str(s) for s in simd))
    else:
        # Older NumPy: library names live in np.__config__.
        legacy = getattr(np, "__config__", None)
        for attr in ("blas_opt_info", "blas_ilp64_opt_info"):
            info = getattr(legacy, attr, None)
            libs = info.get("libraries") if isinstance(info, dict) else None
            if libs:
                build["blas"] = ",".join(libs).lower()
                break
    return {"version": np.__version__, "build": build, "determinism": {}}


def probe_torch():
    import torch

    build = {}
    put(build, "cuda", lambda: torch.version.cuda)
    put(build, "cudnn", lambda: torch.backends.cudnn.version())
    put(build, "hip", lambda: torch.version.hip)  # ROCm
    put(build, "mps_built", lambda: torch.backends.mps.is_built())

    det = {}
    put(det, "cuda_available", lambda: torch.cuda.is_available())
    put(det, "mps_available", lambda: torch.backends.mps.is_available())
    put(det, "deterministic_algorithms", lambda: torch.are_deterministic_algorithms_enabled())
    put(det, "float32_matmul_precision", lambda: torch.get_float32_matmul_precision())
    put(det, "cudnn_benchmark", lambda: torch.backends.cudnn.benchmark)
    put(det, "cudnn_deterministic", lambda: torch.backends.cudnn.deterministic)
    put(det, "tf32_matmul", lambda: torch.backends.cuda.matmul.allow_tf32)
    put(det, "tf32_cudnn", lambda: torch.backends.cudnn.allow_tf32)
    put(det, "num_threads", lambda: torch.get_num_threads())
    return {"version": torch.__version__, "build": build, "determinism": det}


def probe_tensorflow():
    import tensorflow as tf

    build = {}
    info = attempt(lambda: tf.sysconfig.get_build_info()) or {}
    for key in ("cuda_version", "cudnn_version"):
        if info.get(key):
            build[key.replace("_version", "")] = str(info[key])
    if "is_cuda_build" in info:
        build["cuda_build"] = text(bool(info["is_cuda_build"]))

    det = {}
    put(det, "gpu_count", lambda: len(tf.config.list_physical_devices("GPU")))
    put(det, "op_determinism", lambda: tf.config.experimental.is_op_determinism_enabled())
    put(det, "tf32_execution", lambda: tf.config.experimental.tensor_float_32_execution_enabled())
    return {"version": tf.__version__, "build": build, "determinism": det}


def probe_jax():
    import jax

    build = {}
    put(build, "jaxlib", lambda: __import__("jaxlib").__version__)

    det = {}
    put(det, "default_backend", lambda: jax.default_backend())
    put(det, "enable_x64", lambda: jax.config.jax_enable_x64)
    put(det, "default_matmul_precision", lambda: jax.config.jax_default_matmul_precision)
    return {"version": jax.__version__, "build": build, "determinism": det}


PROBES = {
    "base": probe_base,
    "numpy": probe_numpy,
    "torch": probe_torch,
    "tensorflow": probe_tensorflow,
    "jax": probe_jax,
}


def main(argv):
    mode = argv[1] if len(argv) > 1 else "base"
    probe = PROBES.get(mode)
    if probe is None:
        result = {"error": "unknown probe " + repr(mode)}
    else:
        try:
            result = {"ok": probe()}
        except Exception as e:
            result = {"error": type(e).__name__ + ": " + str(e)}
    sys.stdout.write("\n" + MARKER + json.dumps(result) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv)
