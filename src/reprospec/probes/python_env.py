"""Python environment probe: interpreter, packages, frameworks, env vars.

The work happens inside the target interpreter (see _inside.py). This module
picks the interpreter, runs the inside script with it, and turns the results
into manifest objects.

Run directly to see what reprospec reads from an interpreter:

    python -m reprospec.probes.python_env [PATH_TO_PYTHON]
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from reprospec.manifest import Framework, Package, Python, normalize_package_name

_INSIDE = Path(__file__).with_name("_inside.py")
_MARKER = "__REPROSPEC__"

# Framework probe name -> distributions that provide it.
FRAMEWORKS: dict[str, tuple[str, ...]] = {
    "numpy": ("numpy",),
    "torch": ("torch",),
    "tensorflow": ("tensorflow", "tensorflow-macos", "tensorflow-cpu", "tf-nightly"),
    "jax": ("jax",),
}

BASE_TIMEOUT = 60.0
# A first import of TensorFlow or PyTorch on a cold disk can take a while.
FRAMEWORK_TIMEOUT = 180.0


class ProbeError(RuntimeError):
    """The target interpreter couldn't be run at all."""


@dataclass
class PythonEnv:
    python: Python
    frameworks: dict[str, Framework] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    # Problems that didn't stop the capture, e.g. a framework that crashed.
    warnings: list[str] = field(default_factory=list)


def default_python(environ: dict[str, str] | None = None) -> str:
    """The interpreter to inspect when the user doesn't name one.

    reprospec may itself be installed in a private environment (uv tool,
    pipx), so its own interpreter is the last choice, not the first.
    """
    environ = os.environ if environ is None else environ
    bin_dir, exe = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        prefix = environ.get(var)
        if prefix:
            candidate = Path(prefix) / bin_dir / exe
            if candidate.exists():
                return str(candidate)
    path = environ.get("PATH")
    return shutil.which("python3", path=path) or shutil.which("python", path=path) or sys.executable


def probe_python_env(python: str, *, env: dict[str, str] | None = None) -> PythonEnv:
    """Inspect the environment of the interpreter at `python`.

    `env` replaces the subprocess environment (tests use this). By default the
    target inherits reprospec's environment, as it would if the user ran it.
    """
    source = _INSIDE.read_text(encoding="utf-8")
    base_env = dict(os.environ if env is None else env)

    ok, payload = _run(python, source, "base", base_env, BASE_TIMEOUT)
    if not ok:
        raise ProbeError(f"couldn't inspect {python}: {payload}")

    py = payload["python"]
    result = PythonEnv(
        python=Python(
            executable=py.get("executable", ""),
            version=py.get("version", ""),
            implementation=py.get("implementation", ""),
            arch=py.get("arch", ""),
            packages=[Package(p["name"], p.get("version", "")) for p in py.get("packages", [])],
        ),
        env={str(k): str(v) for k, v in payload.get("env", {}).items()},
    )

    installed = {p.name: p.version for p in result.python.packages}
    # Quieter TensorFlow imports. Only for framework subprocesses: the base
    # probe above already recorded the user's real environment variables.
    fw_env = dict(base_env)
    fw_env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    for name, dists in FRAMEWORKS.items():
        dist = next((d for d in dists if normalize_package_name(d) in installed), None)
        if dist is None:
            continue
        ok, payload = _run(python, source, name, fw_env, FRAMEWORK_TIMEOUT)
        if ok:
            result.frameworks[name] = Framework(
                version=str(payload.get("version", "")),
                build={str(k): str(v) for k, v in payload.get("build", {}).items()},
                determinism={str(k): str(v) for k, v in payload.get("determinism", {}).items()},
            )
        else:
            # Keep the installed version so diff still sees the framework.
            result.frameworks[name] = Framework(version=installed[normalize_package_name(dist)])
            result.warnings.append(f"{name}: couldn't inspect ({payload}); recorded version only")
    return result


def _run(
    python: str, source: str, mode: str, env: dict[str, str], timeout: float
) -> tuple[bool, dict | str]:
    """Run one inside probe. Returns (True, payload) or (False, reason)."""
    try:
        proc = subprocess.run(
            [python, "-c", source, mode],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except FileNotFoundError:
        return False, "interpreter not found"
    except PermissionError:
        return False, "interpreter not executable"
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout:.0f}s"
    except OSError as e:
        return False, str(e)

    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_MARKER):
            try:
                data = json.loads(line[len(_MARKER) :])
            except json.JSONDecodeError:
                break
            if "ok" in data:
                return True, data["ok"]
            return False, str(data.get("error", "unknown error"))

    # No result line: the process crashed or isn't a working Python.
    detail = (proc.stderr.strip().splitlines() or [""])[-1]
    reason = f"exited with code {proc.returncode}"
    return False, f"{reason}: {detail}" if detail else reason


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else default_python()
    found = probe_python_env(target)
    print(json.dumps(asdict(found), indent=2))
