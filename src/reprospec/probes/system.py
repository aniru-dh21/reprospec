"""The single point of contact between probes and the real machine.

Probes never call subprocess, open(), or platform.* directly. They go through
a `System`, which tests replace with a fake. Every method is best-effort: it
returns None (or an empty value) instead of raising, because a missing tool or
file on one machine is normal, not an error.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys


class System:
    """The real machine."""

    def __init__(self) -> None:
        self.platform = sys.platform  # "darwin", "linux", ...

    def run(self, *args: str, timeout: float = 5.0) -> str | None:
        """Run a command; return stripped stdout, or None if it failed."""
        try:
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        return result.stdout.strip()

    def read_text(self, path: str) -> str | None:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def listdir(self, path: str) -> list[str]:
        try:
            return sorted(os.listdir(path))
        except OSError:
            return []

    def machine(self) -> str:
        return platform.machine()

    def release(self) -> str:
        return platform.release()

    def mac_ver(self) -> str:
        return platform.mac_ver()[0]

    def cpu_count(self) -> int:
        return os.cpu_count() or 0

    def confstr(self, name: str) -> str | None:
        try:
            return os.confstr(name)
        except (AttributeError, ValueError, OSError):
            return None
