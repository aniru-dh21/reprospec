"""The manifest: reprospec's data contract.

A manifest is a JSON snapshot of an ML environment. `capture` writes one,
`diff` compares two, and `doctor` checks one. Because people commit manifests
to git and read them by hand, the file format follows three rules:

1. Field order is fixed (the order of the dataclass fields below).
2. Lists and maps are sorted, so the same environment always produces a
   byte-identical file.
3. The file carries a schema version. Readers reject newer major versions and
   ignore unknown fields,so minor additions stay backward compatible.

Only the standard is used, and the code supports Python 3.9.
"""

import re
from dataclasses import dataclass
from typing import Any

# "MAJOR.MINOR". Bump MINOR for added optional fields (old readers can still
# load the file). Bump MAJOR for anything that changes or removes a field.
SCHEMA_VERSION = "1.0"

# Accelerator backends reprospec knows about.
BACKENDS = ("cuda", "mps", "rocm", "cpu")


class ManifestError(ValueError):
    """Raised when a manifest file can't be read or understood."""


def normalize_package_name(name: str) -> str:
    """Normalize a distribution name per PEP 503.

    "Scikit_Learn", "scikit.learn" and "scikit-learn" all become
    "scikit-learn", so the same package matches across environments.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


# --- schema ---------------------------------------------------------------


@dataclass
class Tool:
    name: str = "reprospec"
    version: str = ""


# --- helpers --------------------------------------------------------------


def _check_version(version: Any) -> None:
    if not isinstance(version, str) or not version:
        raise ManifestError("missing schema_version")
    major = version.split(".")[0]
    supported = SCHEMA_VERSION.split(".")[0]
    if not major.isdigit():
        raise ManifestError(f"invalid schema_version {version!r}")
    if int(major) > int(supported):
        raise ManifestError(
            f"schema_version {version} is newer than this reprospec supports "
            f"({SCHEMA_VERSION}); upgrade reprospec to read it"
        )
