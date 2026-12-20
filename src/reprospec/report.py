"""Shared pieces of the Markdown reports that `diff` and `doctor` produce.

These reports are made to be pasted into GitHub issues, and their values come
from manifest files that may have been written by someone else. So every value
is escaped: is must not be able to break a table, start a link, or @mention
(and so notify) anyone.
"""

from __future__ import annotations

import re
from pathlib import PurePath

from reprospec import __version__
from reprospec.manifest import Manifest, printable

PROJECT_URL = "https://github.com/aniru-dh21/reprospec.git"

_ZERO_WIDTH_SPACE = "\u200b"
# Characters that could start formatting, a link, HTML or a new table cell
# inside a table cell or a sentence. Escaped with a backslash.
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>|~])")


def _one_line(value: object) -> str:
    return printable(str(value)).replace("\n", " ").replace("\t", " ")


def md_text(value: object) -> str:
    """Plain text that renders exactly as written: no formatting, no links,
    no @mentions, and safe inside a table cell.
    """
    text = _MARKDOWN_SPECIAL.sub(r"\\\1", _one_line(value))
    # A zero-width space after @ keeps GitHub from turning @name into a mention.
    return text.replace("@", "@" + _ZERO_WIDTH_SPACE)


def md_code(value: object) -> str:
    """A value shown as inline code, safe inside a table cell.

    GitHub doesn't create mentions or links inside code, so values stay inert.
    """
    text = _one_line(value)
    if not text:
        return "-"
    # Inside a table, a pipe ends the cell even in code; GitGub accepts \| there.
    text = text.replace("|", "\\|")
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * (longest + 1)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def md_rich(text: str) -> str:
    """Text whose `backticked` parts are shown as inline code.

    reprospec's own messages mark commands with backticks. Every piece still
    goes through md_text or md_code, so a manifest value inside a message
    can't escape the escaping, however many backticks it carries.
    """
    parts = re.split(r"`([^`]*)`", _one_line(text))
    return "".join(md_code(p) if i % 2 else md_text(p) for i, p in enumerate(parts))
