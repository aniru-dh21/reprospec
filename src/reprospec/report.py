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