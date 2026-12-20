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

def file_label(path: str) -> str:
    """Just the file name, so reports don't reveal folders or usernames."""
    return PurePath(path).name or path

def footer(command: str) -> str:
    return (
        f"<sub>Generated with [reprospec]({PROJECT_URL}) {md_text(__version__)}: "
        f"<code>{command}</code></sub>"
    )

def summary_rows(manifest: Manifest) -> list[tuple[str, str]]:
    """The facts a maintainer asks for first, as (label, value) pairs."""
    host, py, acc = manifest.host, manifest.python, manifest.accelerator
    os_name = " ".join(p for p in (host.os.name, host.os.version) if p)
    rows = [
        ("OS", f"{os_name} ({host.arch})" if host.arch else os_name),
        ("CPU", host.cpu.model),
        ("Accelerator", _accelerator(manifest)),
        ("Python", f"{py.version} ({py.arch})" if py.arch else py.version),
    ]
    if manifest.is_rosetta:
        rows[-1] = ("Python", rows[-1][1] + ", under Rosetta")
    names = {"torch": "PyTorch", "tensorflow": "TensorFlow", "jax": "JAX", "numpy": "NumPy"}
    for key, label in names.items():
        fw = manifest.frameworks.get(key)
        if fw is not None:
            rows.append((label, _framework(manifest, key)))
    if acc.backend == "cuda" and acc.versions.get("driver"):
        rows.append(("NVIDIA driver", acc.versions["driver"]))
    rows.append(("Recorded by", "record() in a script" if manifest.is_runtime else "capture"))
    return rows

def _accelerator(m: Manifest) -> str:
    acc = m.accelerator
    if acc.backend == "cpu" or not acc.devices:
        return acc.backend
    counts: dict[str, int] = {}
    for device in acc.devices:
        counts[device.name] = counts.get(device.name, 0) + 1
    devices = ", ".join(f"{n}x {name}" if n > 1 else name for name, n in counts.items())
    return f"{acc.backend}: {devices}"

def _framework(m: Manifest, key: str) -> str:
    fw = m.frameworks[key]
    if not m.inspected(key):
        return f"{fw.version} (not imported)"
    details = []
    if key == "torch":
        cuda = fw.build.get("cuda", "none")
        if cuda not in ("", "none"):
            details.append(f"CUDA {cuda}")
        if fw.determinism.get("mps_available") == "true":
            details.append("MPS available")
    if key == "numpy" and fw.build.get("blas"):
        details.append(fw.build["blas"])
    return f"{fw.version} ({', '.join(details)})" if details else fw.version