"""
Command-line entry point.

Subcommands are registered here and implemented in their own modules.
"""

from __future__ import annotations

import argparse
import platform
import sys
from collections.abc import Sequence

from reprospec import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reprospec", description="Capture, compare, and lint ML environments."
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"reprospec {__version__} (Python {platform.python_version()}, "
        f"{platform.system()} {platform.machine()})",
    )
    parser.add_subparsers(dest="command", metavar="<command>")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help(sys.stderr)
        return 2

    parser.error(f"unknown command {args.command!r}")
    return 2  # unreachable; parser.error exits
