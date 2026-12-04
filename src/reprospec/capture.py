"""The capture command: run every probe and assemble one manifest."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from reprospec import __version__
from reprospec.manifest import Manifest, Tool
from reprospec.probes.accelerator import probe_accelerator
from reprospec.probes.host import probe_host
from reprospec.probes.python_env import ProbeError, default_python, probe_python_env
from reprospec.probes.system import System


def capture(
    python: str,
    *,
    system: System | None = None,
    env: dict[str, str] | None = None,
    now: datetime | None = None,
    home: str | None = None,
) -> tuple[Manifest, list[str]]:
    """Capture the environment of the interpreter at `python`.

    Returns the manifest and a list of warnings (problems that didn't stop the
    capture). Raises ProbeError if the interpreter can't be inspected at all.
    """
    system = system or System()
    host = probe_host(system)
    py_env = probe_python_env(python, env=env)
    accelerator = probe_accelerator(host, py_env.frameworks, system)

    py_env.python.executable = tidy_path(py_env.python.executable, home)
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    manifest = Manifest(
        captured_at=stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        tool=Tool(version=__version__),
        host=host,
        accelerator=accelerator,
        python=py_env.python,
        frameworks=py_env.frameworks,
        env=py_env.env,
    )
    # Put lists in canonical order, so the returned manifest equals the one
    # that will be read back from disk.
    return Manifest.from_dict(manifest.to_dict()), py_env.warnings


def tidy_path(path: str, home: str | None = None) -> str:
    """Replace the home folder with ~ so manifests don't reveal usernames."""
    home = str(Path.home()) if home is None else home
    home = home.rstrip("/\\")
    if not home or not path:
        return path
    if path == home:
        return "~"
    for sep in {os.sep, "/"}:
        if path.startswith(home + sep):
            return "~" + path[len(home) :]
    return path


def summarize(manifest: Manifest) -> list[str]:
    """A few human-readable lines about what was captured."""
    py = manifest.python
    lines = [f"Inspected {py.executable} (Python {py.version}, {py.arch})"]
    if manifest.is_rosetta:
        lines.append("  note: this Python runs under Rosetta (x86_64 on an arm64 Mac)")

    acc = manifest.accelerator
    names = sorted({d.name for d in acc.devices if d.name})
    detail = f" ({', '.join(names)})" if names else ""
    lines.append(f"Accelerator: {acc.backend}{detail}")

    if manifest.frameworks:
        found = ", ".join(
            f"{name} {fw.version}" for name, fw in sorted(manifest.frameworks.items())
        )
        lines.append(f"Frameworks: {found}")
    else:
        lines.append("Frameworks: none found")
    lines.append(f"Packages: {len(py.packages)}")
    return lines


# --- command line -------------------------------------------------------------


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "capture",
        help="record this environment as a manifest",
        description=(
            "Record the current ML environment as a manifest: hardware, "
            "accelerator, Python, packages, frameworks and the environment "
            "variables that affect results."
        ),
    )
    parser.add_argument(
        "--python",
        metavar="PATH",
        help="interpreter to inspect (default: the active virtualenv or conda "
        "env, otherwise python3 on your PATH)",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="write the manifest to FILE (default: standard output)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="don't print the summary",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    python = args.python or default_python()
    try:
        manifest, warnings = capture(python)
    except ProbeError as e:
        print(f"reprospec: error: {e}", file=sys.stderr)
        return 1

    if not args.quiet:
        for line in summarize(manifest):
            print(line, file=sys.stderr)
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)

    if args.output and args.output != "-":
        try:
            manifest.save(args.output)
        except OSError as e:
            print(
                f"reprospec: error: couldn't write {args.output}: {e.strerror or e}",
                file=sys.stderr,
            )
            return 1
        if not args.quiet:
            print(f"Wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(manifest.to_json())
    return 0
