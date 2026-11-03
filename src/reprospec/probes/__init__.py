"""Probes that read facts about the current machine and environment.

Each probe takes a `System` so tests can replace the real machine with a fake
one. That's how the macOS code is tested on Linux and the other way round.
"""

from reprospec.probes.system import System

__all__ = ["System"]
