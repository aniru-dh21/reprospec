"""Command-line entry point.

Each command lives in its own module, which provides `add_parser` to register
its arguments and a handler that returns the exit code.
"""

from __future__ import annotations

import argparse
import platform
import sys
from collections.abc import Sequence

from reprospec import __version__, capture, diff, doctor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reprospec",
        description="Capture, compare, and lint ML environments.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"reprospec {__version__} (Python {platform.python_version()}, "
        f"{platform.system()} {platform.machine()})",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")
    capture.add_parser(subparsers)
    diff.add_parser(subparsers)
    doctor.add_parser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help(sys.stderr)
        return 2
    return args.handler(args)
