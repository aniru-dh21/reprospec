"""Record the environment from inside a running script.

    import torch
    import reprospec

    reprospec.seed_everything(42)
    torch.backends.cudnn.benchmark = False      # ... your setup ...
    reprospec.record("run.json", data="data/train.csv")

Unlike `reprospec capture`, which inspects an environment from outside and
sees each framework as it is right after import, record() runs in your
process. It sees the settings your script actually uses, and adds what only a
running script knows: the git commit, the seeds and the data.
"""

from __future__ import annotations

import hashlib
import os
import random
import sys
import warnings
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Union

from reprospec.capture import tidy_path
from reprospec.manifest import Framework, Manifest, Package, Python, Run, Tool
from reprospec.manifest import normalize_package_name as _norm
from reprospec.probes import _inside
from reprospec.probes.accelerator import probe_accelerator
from reprospec.probes.host import probe_host
from reprospec.probes.python_env import FRAMEWORKS
from reprospec.probes.system import System

PathLike = Union[str, "os.PathLike[str]"]

# The seed given to seed_everything(), picked up by record().
_seed: int | None = None


def seed_everything(seed: int) -> int:
    """Seed Python's random, NumPy, and PyTorch and TensorFlow if they're imported.

    Call it after your imports. The seed is remembered, so record() stores it
    without being told. Returns the seed. (JAX has no global seed: pass
    jax.random.PRNGKey(seed) explicitly.)
    """
    global _seed
    seed = int(seed)
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be between 0 and 2**32 - 1, got {seed}")

    random.seed(seed)
    numpy = sys.modules.get("numpy")
    if numpy is None:
        try:
            import numpy
        except ImportError:
            numpy = None
    if numpy is not None:
        numpy.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)  # seeds the CPU and every CUDA and MPS device
    tensorflow = sys.modules.get("tensorflow")
    if tensorflow is not None and hasattr(tensorflow, "random"):
        tensorflow.random.set_seed(seed)

    _seed = seed
    return seed


def record(
    path: PathLike | None = None,
    *,
    seed: int | None = None,
    data: PathLike | Iterable[PathLike] | None = None,
    notes: dict[str, object] | None = None,
    system: System | None = None,
    home: str | None = None,
) -> Manifest:
    """Record this process's environment and, if `path` is given, save it.

    seed:  the seed this run used, if you didn't call seed_everything().
    data:  files or folders to fingerprint (SHA-256). Hashing reads every byte,
           so it takes about a second per gigabyte.
    notes: anything else worth keeping with the run, e.g. {"config": "large"}.

    Returns the manifest. Problems that don't stop the record (a framework
    that couldn't be inspected) are reported as RuntimeWarnings.
    """
    from reprospec import __version__

    # Hash first: a mistyped data path should fail before anything else runs.
    fingerprints = _fingerprint(data, home)

    system = system or System()
    host = probe_host(system)
    base = _inside.probe_base()  # the same probe capture uses, run in-process
    py = base["python"]
    python = Python(
        executable=tidy_path(py["executable"], home),
        version=py["version"],
        implementation=py["implementation"],
        arch=py["arch"],
        packages=[Package(p["name"], p.get("version", "")) for p in py["packages"]],
    )
    installed = {p.name: p.version for p in python.packages}

    frameworks: dict[str, Framework] = {}
    not_imported: list[str] = []
    problems: list[str] = []
    for name, dists in FRAMEWORKS.items():
        dist = next((_norm(d) for d in dists if _norm(d) in installed), None)
        if name in sys.modules:
            try:
                info = _inside.PROBES[name]()
                frameworks[name] = Framework(
                    version=str(info.get("version", "")),
                    build={str(k): str(v) for k, v in info.get("build", {}).items()},
                    determinism={str(k): str(v) for k, v in info.get("determinism", {}).items()},
                )
            except Exception as e:
                problems.append(f"{name}: couldn't inspect ({type(e).__name__}: {e})")
                if dist:
                    frameworks[name] = Framework(version=installed[dist])
        elif dist is not None:
            # Installed but unused: importing it just to look could be slow or
            # claim GPU memory, so record the version and mark it.
            frameworks[name] = Framework(version=installed[dist])
            not_imported.append(name)

    script = _script()
    commit, dirty = _git(system, script)
    run = Run(
        mode="runtime",
        script=tidy_path(script, home),
        git_commit=commit,
        git_dirty=dirty,
        seeds=_seeds(seed),
        data=fingerprints,
        not_imported=not_imported,
        notes={str(k): str(v) for k, v in (notes or {}).items()},
    )
    manifest = Manifest(
        captured_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        tool=Tool(version=__version__),
        host=host,
        accelerator=probe_accelerator(host, frameworks, system),
        python=python,
        frameworks=frameworks,
        env={str(k): str(v) for k, v in base["env"].items()},
        run=run,
    )
    manifest = Manifest.from_dict(manifest.to_dict())  # canonical order

    if path is not None:
        manifest.save(path)
    for problem in problems:
        warnings.warn(f"reprospec: {problem}", RuntimeWarning, stacklevel=2)
    return manifest


# --- helpers ------------------------------------------------------------------------


def _seeds(explicit: int | None) -> dict[str, str]:
    seeds: dict[str, str] = {}
    chosen = explicit if explicit is not None else _seed
    if chosen is not None:
        seeds["seed"] = str(int(chosen))
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            # The seed of PyTorch's default generator: the one you set with
            # torch.manual_seed, or a random one if you never set it.
            seeds["torch"] = str(torch.initial_seed())
        except Exception:
            pass
    return seeds


def _script() -> str:
    """The running script, or "" for an interactive session."""
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 in ("", "-c", "-m") or not os.path.exists(argv0):
        return ""
    return os.path.abspath(argv0)


def _git(system: System, script: str) -> tuple[str, str]:
    """(commit, "true"/"false" dirty) for the script's repository, or ("", "")."""
    where = os.path.dirname(script) if script else os.getcwd()
    commit = system.run("git", "-C", where, "rev-parse", "HEAD")
    if not commit:
        return "", ""
    # Untracked files (outputs, downloaded data) don't count as changes.
    status = system.run("git", "-C", where, "status", "--porcelain", "--untracked-files=no")
    if status is None:
        return commit, ""
    return commit, "true" if status else "false"


def _fingerprint(data: PathLike | Iterable[PathLike] | None, home: str | None) -> dict[str, str]:
    if data is None:
        return {}
    paths = [data] if isinstance(data, (str, os.PathLike)) else list(data)
    out: dict[str, str] = {}
    for item in paths:
        path = Path(item)
        if not path.exists():
            raise FileNotFoundError(f"reprospec.record: data path not found: {path}")
        out[tidy_path(str(item), home)] = "sha256:" + _hash_path(path)
    return out


def _hash_path(path: Path) -> str:
    if path.is_file():
        return _hash_file(path)
    # A folder: hash every file's relative path and contents, in a fixed order.
    combined = hashlib.sha256()
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for name in sorted(files):
            file = Path(root) / name
            relative = file.relative_to(path).as_posix()
            combined.update(relative.encode() + b"\0" + _hash_file(file).encode() + b"\n")
    return combined.hexdigest()


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
