"""The diff command: explain how two environments differ, most important first.

Every difference is graded by how likely it is to change numerical results:

    CRITICAL  results are not expected to match (different GPU backend,
              framework version, CUDA build, ...)
    HIGH      a likely cause of small differences (determinism settings,
              math library, numerically sensitive packages, ...)
    MEDIUM    can matter in some workloads (drivers, CPU model, threads, ...)
    LOW       rarely matters (other packages, OS version, ...)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum

from reprospec.manifest import Manifest, ManifestError, printable
from reprospec.report import (
    MAX_ROWS,
    add_format_option,
    chosen_format,
    file_label,
    footer,
    md_code,
    md_rich,
    md_text,
    summary_table,
)


class Impact(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class Finding:
    impact: Impact
    field: str
    reference: str
    test: str
    note: str


ABSENT = "(absent)"
UNSET = "(unset)"

# --- what counts as what ---------------------------------------------------------

# Display names, and how much a version change matters, per framework.
_FRAMEWORKS = {
    "torch": ("PyTorch", Impact.CRITICAL),
    "tensorflow": ("TensorFlow", Impact.CRITICAL),
    "jax": ("JAX", Impact.CRITICAL),
    "numpy": ("NumPy", Impact.HIGH),
}

# Distributions already covered by the frameworks section.
_FRAMEWORK_DISTS = {
    "numpy",
    "torch",
    "tensorflow",
    "tensorflow-macos",
    "tensorflow-cpu",
    "tf-nightly",
    "jax",
    "jaxlib",
    "reprospec",  # our own version is not part of the environment
}

# Packages whose version can change numerical results on its own.
NUMERIC_PACKAGES = {
    "accelerate",
    "cupy",
    "diffusers",
    "flash-attn",
    "keras",
    "lightgbm",
    "numba",
    "onnxruntime",
    "opencv-python",
    "opencv-python-headless",
    "pandas",
    "pillow",
    "scikit-learn",
    "scipy",
    "sentence-transformers",
    "tensorflow-metal",
    "timm",
    "tokenizers",
    "torchaudio",
    "torchvision",
    "transformers",
    "triton",
    "xformers",
    "xgboost",
}

# Environment variables, by how much a difference matters. Every variable that
# capture records must appear here (a test checks this).
ENV_IMPACT = {
    # Determinism and precision switches
    "CUBLAS_WORKSPACE_CONFIG": Impact.HIGH,
    "PYTHONHASHSEED": Impact.HIGH,
    "TF_DETERMINISTIC_OPS": Impact.HIGH,
    "TF_CUDNN_DETERMINISTIC": Impact.HIGH,
    "TF_ENABLE_ONEDNN_OPTS": Impact.HIGH,
    "NVIDIA_TF32_OVERRIDE": Impact.HIGH,
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": Impact.HIGH,
    "PYTORCH_ENABLE_MPS_FALLBACK": Impact.HIGH,
    "MKL_CBWR": Impact.HIGH,
    "XLA_FLAGS": Impact.HIGH,
    "JAX_ENABLE_X64": Impact.HIGH,
    "JAX_DEFAULT_MATMUL_PRECISION": Impact.HIGH,
    # Thread counts
    "OMP_NUM_THREADS": Impact.MEDIUM,
    "MKL_NUM_THREADS": Impact.MEDIUM,
    "OPENBLAS_NUM_THREADS": Impact.MEDIUM,
    "NUMEXPR_NUM_THREADS": Impact.MEDIUM,
    "VECLIB_MAXIMUM_THREADS": Impact.MEDIUM,
    # Device selection and debugging
    "CUDA_VISIBLE_DEVICES": Impact.LOW,
    "CUDA_LAUNCH_BLOCKING": Impact.LOW,
}

_ENV_NOTES = {
    Impact.HIGH: "Determinism or precision setting differs.",
    Impact.MEDIUM: "Thread count differs: parallel sums can add up in a different order.",
    Impact.LOW: "Device or debugging setting differs.",
}

# Variables whose effect deserves its own explanation.
_ENV_SPECIFIC_NOTES = {
    "CUBLAS_WORKSPACE_CONFIG": "Needed for deterministic cuBLAS (e.g. :4096:8).",
    "PYTHONHASHSEED": "Changes hash order, and with it the order of sets and some data splits.",
    "PYTORCH_ENABLE_MPS_FALLBACK": "Ops that MPS doesn't support silently run on the CPU.",
    "NVIDIA_TF32_OVERRIDE": "Forces TF32 on or off for all CUDA libraries.",
    "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "Forces TF32 matmuls in PyTorch.",
    "TF_ENABLE_ONEDNN_OPTS": "oneDNN optimizations change floating-point results slightly.",
    "MKL_CBWR": "MKL's reproducibility mode differs.",
    "JAX_ENABLE_X64": "JAX 64-bit mode differs: default dtypes change.",
    "CUDA_VISIBLE_DEVICES": "Different GPUs are visible.",
}

_BUILD_NAMES = {"cuda": "CUDA", "cudnn": "cuDNN", "hip": "ROCm (HIP)", "jaxlib": "jaxlib"}

# Framework settings that decide whether the GPU is used at all.
_AVAILABILITY = {"cuda_available", "mps_available", "gpu_count", "default_backend"}

_SETTING_NOTES = {
    "deterministic_algorithms": "Deterministic-algorithm enforcement differs.",
    "cudnn_benchmark": "cuDNN benchmark mode picks algorithms per run when enabled.",
    "cudnn_deterministic": "cuDNN deterministic mode differs.",
    "tf32_matmul": "TF32 matmuls trade precision for speed on Ampere and newer GPUs.",
    "tf32_cudnn": "TF32 convolutions trade precision for speed on Ampere and newer GPUs.",
    "float32_matmul_precision": "float32 matmul precision setting differs.",
    "op_determinism": "TensorFlow op determinism differs.",
    "tf32_execution": "TensorFlow TF32 execution differs.",
    "enable_x64": "JAX 64-bit mode differs: default dtypes change.",
    "default_matmul_precision": "JAX matmul precision differs.",
}

# --- comparison ---------------------------------------------------------------------


def compare(ref: Manifest, test: Manifest) -> list[Finding]:
    """All differences between two manifests, most important first."""
    found: list[Finding] = []

    def add(impact: Impact, field: str, a: object, b: object, note: str) -> None:
        a, b = _show(a), _show(b)
        if a != b:
            found.append(Finding(impact, field, a, b, note))

    _host(ref, test, add)
    _accelerator(ref, test, add)
    _python(ref, test, add)
    _frameworks(ref, test, add)
    _packages(ref, test, add)
    _env(ref, test, add)
    _run(ref, test, add)
    return sorted(found, key=lambda f: (-f.impact, f.field))


def _host(ref: Manifest, test: Manifest, add) -> None:
    a, b = ref.host, test.host
    add(
        Impact.HIGH,
        "host.arch",
        a.arch,
        b.arch,
        "Different CPU architecture: different machine code and math library paths.",
    )
    add(
        Impact.MEDIUM,
        "host.cpu.model",
        a.cpu.model,
        b.cpu.model,
        "Different CPU: math libraries can pick different code paths.",
    )
    threads_pinned = any(
        ref.env.get(v) and ref.env.get(v) == test.env.get(v)
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    )
    add(
        Impact.LOW if threads_pinned else Impact.MEDIUM,
        "host.cpu.logical_cores",
        a.cpu.logical_cores,
        b.cpu.logical_cores,
        "Different core count: default thread counts differ unless pinned.",
    )
    add(Impact.LOW, "host.cpu.physical_cores", a.cpu.physical_cores, b.cpu.physical_cores, "")
    add(
        Impact.MEDIUM,
        "host.libc",
        _join(a.libc.name, a.libc.version),
        _join(b.libc.name, b.libc.version),
        "Different C library: low-level math functions can round differently.",
    )
    add(Impact.LOW, "host.os", _join(a.os.name, a.os.version), _join(b.os.name, b.os.version), "")
    add(Impact.LOW, "host.os.kernel", a.os.kernel, b.os.kernel, "")


def _accelerator(ref: Manifest, test: Manifest, add) -> None:
    a, b = ref.accelerator, test.accelerator
    if a.backend != b.backend:
        add(
            Impact.CRITICAL,
            "accelerator.backend",
            a.backend,
            b.backend,
            "Different accelerator: GPU kernels differ, so results won't match exactly.",
        )
        return  # comparing drivers or devices across backends means nothing

    names_a = sorted(d.name for d in a.devices)
    names_b = sorted(d.name for d in b.devices)
    if set(names_a) != set(names_b):
        add(
            Impact.HIGH,
            "accelerator.devices",
            _devices(names_a),
            _devices(names_b),
            "Different GPU model: kernels are tuned per chip.",
        )
    elif len(names_a) != len(names_b):
        add(
            Impact.MEDIUM,
            "accelerator.devices",
            _devices(names_a),
            _devices(names_b),
            "Different number of GPUs: matters for multi-GPU runs.",
        )
    add(
        Impact.CRITICAL,
        "accelerator.compute_capability",
        ",".join(sorted({d.compute_capability for d in a.devices if d.compute_capability})),
        ",".join(sorted({d.compute_capability for d in b.devices if d.compute_capability})),
        "Different CUDA compute capability: different kernels are selected.",
    )

    notes = {
        "driver": "Different GPU driver.",
        "cuda": "The drivers support different CUDA versions.",
        "nvcc": "Different system CUDA toolkit.",
        "metal": "Different Metal version.",
        "hip": "Different ROCm (HIP) version.",
    }
    for key in sorted(set(a.versions) | set(b.versions)):
        impact = Impact.MEDIUM
        note = notes.get(key, "Accelerator software differs.")
        if key == "macos" and a.backend == "mps":
            impact = Impact.HIGH
            note = "Different macOS: MPS kernels ship with macOS and change between versions."
        elif key == "hip":
            impact = Impact.HIGH
        add(
            impact,
            f"accelerator.versions.{key}",
            a.versions.get(key, ABSENT),
            b.versions.get(key, ABSENT),
            note,
        )


def _python(ref: Manifest, test: Manifest, add) -> None:
    a, b = ref.python, test.python
    if _minor(a.version) != _minor(b.version):
        add(
            Impact.HIGH,
            "python.version",
            a.version,
            b.version,
            "Different Python minor version: different package builds get installed.",
        )
    else:
        add(Impact.LOW, "python.version", a.version, b.version, "Patch release differs.")
    add(
        Impact.HIGH,
        "python.implementation",
        a.implementation,
        b.implementation,
        "Different Python implementation.",
    )
    if ref.host.arch == test.host.arch:  # otherwise host.arch already explains it
        rosetta = ref.is_rosetta or test.is_rosetta
        add(
            Impact.HIGH,
            "python.arch",
            a.arch,
            b.arch,
            "One Python runs under Rosetta (x86_64 emulation): different math "
            "libraries, and no MPS."
            if rosetta
            else "Python is built for a different architecture.",
        )


def _frameworks(ref: Manifest, test: Manifest, add) -> None:
    for name in sorted(set(ref.frameworks) | set(test.frameworks)):
        title, version_impact = _FRAMEWORKS.get(name, (name, Impact.HIGH))
        fa, fb = ref.frameworks.get(name), test.frameworks.get(name)
        if fa is None or fb is None:
            add(
                version_impact,
                f"frameworks.{name}",
                fa.version if fa else ABSENT,
                fb.version if fb else ABSENT,
                f"{title} is installed in only one environment.",
            )
            continue

        add(
            version_impact,
            f"frameworks.{name}.version",
            fa.version,
            fb.version,
            _version_note(fa.version, fb.version),
        )
        if not (ref.inspected(name) and test.inspected(name)):
            continue  # a script that never imported it: no settings to compare
        for key in sorted(set(fa.build) | set(fb.build)):
            impact, note = _build_rule(name, key)
            add(
                impact,
                f"frameworks.{name}.build.{key}",
                fa.build.get(key, ABSENT),
                fb.build.get(key, ABSENT),
                note,
            )
        for key in sorted(set(fa.determinism) | set(fb.determinism)):
            if key in _AVAILABILITY:
                impact = Impact.CRITICAL
                note = "The GPU is usable in only one environment: one runs on GPU, one on CPU."
            elif key == "num_threads":
                impact, note = Impact.MEDIUM, _ENV_NOTES[Impact.MEDIUM]
            else:
                impact = Impact.HIGH
                note = _SETTING_NOTES.get(key, "Determinism or precision setting differs.")
            add(
                impact,
                f"frameworks.{name}.{key}",
                fa.determinism.get(key, ABSENT),
                fb.determinism.get(key, ABSENT),
                note,
            )


def _build_rule(framework: str, key: str) -> tuple[Impact, str]:
    if key in ("blas", "lapack"):
        return Impact.HIGH, "Different math library: results can differ in the last digits."
    if key == "simd":
        return Impact.MEDIUM, "Different CPU instruction sets: NumPy takes different code paths."
    if key in _BUILD_NAMES:
        return Impact.CRITICAL, f"Built against a different {_BUILD_NAMES[key]}: different kernels."
    if key == "mps_built":
        return Impact.HIGH, "MPS support is built into only one PyTorch."
    return Impact.MEDIUM, "Build detail differs."


def _packages(ref: Manifest, test: Manifest, add) -> None:
    a, b = ref.package_versions(), test.package_versions()
    for name in sorted((set(a) | set(b)) - _FRAMEWORK_DISTS):
        numeric = name in NUMERIC_PACKAGES
        va, vb = a.get(name, ABSENT), b.get(name, ABSENT)
        if ABSENT in (va, vb):
            note = "Installed in only one environment."
        elif numeric:
            note = "Numerically sensitive package: versions can change results."
        else:
            note = "Package version differs."
        add(Impact.HIGH if numeric else Impact.LOW, f"packages.{name}", va, vb, note)


def _env(ref: Manifest, test: Manifest, add) -> None:
    for var in sorted(set(ref.env) | set(test.env)):
        impact = ENV_IMPACT.get(var, Impact.MEDIUM)
        add(
            impact,
            f"env.{var}",
            ref.env.get(var, UNSET),
            test.env.get(var, UNSET),
            _ENV_SPECIFIC_NOTES.get(var, _ENV_NOTES[impact]),
        )


def _run(ref: Manifest, test: Manifest, add) -> None:
    a, b = ref.run, test.run
    if a.mode != b.mode:
        add(
            Impact.MEDIUM,
            "run.mode",
            a.mode or "capture",
            b.mode or "capture",
            "One is a record from inside a script, the other a capture from outside: "
            "framework settings show the script's values in one and import defaults in the other.",
        )
    if not (ref.is_runtime and test.is_runtime):
        return  # only runtime records have run details to compare

    add(Impact.HIGH, "run.git_commit", a.git_commit, b.git_commit, "Different code.")
    add(
        Impact.MEDIUM,
        "run.git_dirty",
        a.git_dirty,
        b.git_dirty,
        "One run had uncommitted changes, so its code may differ from the commit.",
    )
    for key in sorted(set(a.seeds) | set(b.seeds)):
        add(
            Impact.HIGH,
            f"run.seeds.{key}",
            a.seeds.get(key, UNSET),
            b.seeds.get(key, UNSET),
            "Different random seed: initial weights, shuffling and dropout differ.",
        )
    for path in sorted(set(a.data) | set(b.data)):
        both = path in a.data and path in b.data
        add(
            Impact.CRITICAL if both else Impact.MEDIUM,
            f"run.data.{path}",
            _short_hash(a.data.get(path, ABSENT)),
            _short_hash(b.data.get(path, ABSENT)),
            "Different data." if both else "Data fingerprinted in only one run.",
        )
    add(Impact.LOW, "run.script", a.script, b.script, "")
    for key in sorted(set(a.notes) | set(b.notes)):
        add(Impact.LOW, f"run.notes.{key}", a.notes.get(key, ABSENT), b.notes.get(key, ABSENT), "")


def _short_hash(value: str) -> str:
    """sha256:abc...xyz -> sha256:abc123def456 (enough to tell them apart)."""
    if value.startswith("sha256:"):
        return value[:19]
    return value


# --- small helpers ------------------------------------------------------------------


def _show(value: object) -> str:
    text = "" if value is None else str(value)
    return text if text else ABSENT


def _join(*parts: str) -> str:
    return " ".join(p for p in parts if p)


def _minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


def _devices(names: list[str]) -> str:
    counts = Counter(names)
    return ", ".join(f"{n}x {name}" if n > 1 else name for name, n in sorted(counts.items()))


def _version_note(a: str, b: str) -> str:
    base_a, _, local_a = a.partition("+")
    base_b, _, local_b = b.partition("+")
    if base_a == base_b and local_a != local_b:
        return f"Same release, different build ({local_a or 'default'} vs {local_b or 'default'})."
    return "Different version: a leading cause of different results."


# --- output -------------------------------------------------------------------------


def format_text(
    findings: list[Finding], ref_name: str, test_name: str, show_all: bool = False
) -> str:
    counts = Counter(f.impact for f in findings)
    shown = [f for f in findings if show_all or f.impact > Impact.LOW]
    hidden = len(findings) - len(shown)

    lines = [f"Reference: {ref_name}", f"Compared:  {test_name}", ""]
    for f in shown:
        lines.append(f"{f.impact.name:<8}  {f.field}: {f.reference} -> {f.test}")
        if f.note:
            lines.append(f"{'':<8}  {f.note}")
    if shown:
        lines.append("")

    if not findings:
        lines.append("No differences.")
    else:
        summary = ", ".join(
            f"{counts[level]} {level.label}"
            for level in sorted(Impact, reverse=True)
            if counts[level]
        )
        if hidden:
            summary += f" ({hidden} low hidden; use --all to show)"
        if not shown:
            lines.append("No differences likely to affect results.")
        lines.append(f"Summary: {summary}")
    return printable("\n".join(lines)) + "\n"


def format_json(findings: list[Finding], ref_name: str, test_name: str) -> str:
    counts = Counter(f.impact.label for f in findings)
    data = {
        "reference": ref_name,
        "test": test_name,
        "counts": {
            level.label: counts.get(level.label, 0) for level in sorted(Impact, reverse=True)
        },
        "findings": [
            {
                "impact": f.impact.label,
                "field": f.field,
                "reference": f.reference,
                "test": f.test,
                "note": f.note,
            }
            for f in findings
        ],
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def format_markdown(
    findings: list[Finding],
    ref: Manifest,
    test: Manifest,
    ref_name: str,
    test_name: str,
) -> str:
    """A report to paste into a GitHub issue: a summary of both environments,
    then the differences, with low-impact ones collapsed."""
    a, b = file_label(ref_name), file_label(test_name)
    counts = Counter(f.impact for f in findings)
    lines = ["### Environment comparison", ""]
    if findings:
        summary = ", ".join(
            f"{counts[level]} {level.label}"
            for level in sorted(Impact, reverse=True)
            if counts[level]
        )
        lines.append(f"**{summary}** between {md_code(a)} (reference) and {md_code(b)}.")
    else:
        lines.append(f"No differences between {md_code(a)} and {md_code(b)}.")
    lines += ["", summary_table([(a, ref), (b, test)]), ""]

    def table(rows: list[Finding]) -> list[str]:
        out = [
            f"| Impact | What differs | {md_text(a)} | {md_text(b)} | Why it matters |",
            "|---|---|---|---|---|",
        ]
        for f in rows[:MAX_ROWS]:
            impact = f"**{f.impact.label}**" if f.impact >= Impact.HIGH else f.impact.label
            out.append(
                f"| {impact} | {md_code(f.field)} | {md_code(f.reference)} "
                f"| {md_code(f.test)} | {md_rich(f.note)} |"
            )
        if len(rows) > MAX_ROWS:
            out += ["", f"...and {len(rows) - MAX_ROWS} more. Run `reprospec diff --all` for all."]
        return out

    important = [f for f in findings if f.impact > Impact.LOW]
    low = [f for f in findings if f.impact == Impact.LOW]
    if important:
        lines += ["#### Differences that can change results", "", *table(important), ""]
    if low:
        lines += [
            "<details>",
            f"<summary>{len(low)} low-impact difference{'s' if len(low) != 1 else ''}</summary>",
            "",
            *table(low),
            "",
            "</details>",
            "",
        ]
    lines.append(footer("reprospec diff --format markdown"))
    return "\n".join(lines) + "\n"


# --- command line -------------------------------------------------------------------

_FAIL_LEVELS = {level.label: level for level in Impact}


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "diff",
        help="explain how two environments differ",
        description=(
            "Compare two manifests and list the differences that can change "
            "results, most important first. Exits 0 if nothing at or above "
            "--fail-on is found, 1 if something is, and 2 on errors."
        ),
    )
    parser.add_argument("reference", help="the manifest to compare against (e.g. the good run)")
    parser.add_argument("test", help="the manifest to check (e.g. the run that differs)")
    parser.add_argument("-a", "--all", action="store_true", help="also show low-impact differences")
    add_format_option(parser)
    parser.add_argument(
        "--fail-on",
        choices=[*sorted(_FAIL_LEVELS, key=lambda k: -_FAIL_LEVELS[k]), "never"],
        default="high",
        help="lowest impact that makes the exit code 1 (default: high)",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    try:
        ref = Manifest.load(args.reference)
        test = Manifest.load(args.test)
    except ManifestError as e:
        print(f"reprospec: error: {e}", file=sys.stderr)
        return 2

    output = chosen_format(args)
    if output is None:
        print("reprospec: error: --json can't be combined with --format markdown", file=sys.stderr)
        return 2

    findings = compare(ref, test)
    if output == "json":
        sys.stdout.write(format_json(findings, args.reference, args.test))
    elif output == "markdown":
        sys.stdout.write(format_markdown(findings, ref, test, args.reference, args.test))
    else:
        sys.stdout.write(format_text(findings, args.reference, args.test, args.all))

    if args.fail_on == "never":
        return 0
    threshold = _FAIL_LEVELS[args.fail_on]
    return 1 if any(f.impact >= threshold for f in findings) else 0
