"""The doctor command: check one environment for reproducibility problems.

Each check looks at a manifest and may report an issue with a severity, a
stable id (usable with --ignore), an explanation and a one-line fix.

    ERROR    results or speed are badly affected (GPU unused, Rosetta, ...)
    WARNING  a known source of run-to-run differences
    INFO     worth knowing; often fine

Framework settings are recorded as they are right after import. A training
script can change them, so checks on those settings are INFO only.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum

from reprospec.capture import capture
from reprospec.manifest import Framework, Manifest, ManifestError, printable
from reprospec.probes.python_env import ProbeError, default_python
from reprospec.report import (
    MAX_ROWS,
    add_format_option,
    chosen_format,
    file_label,
    footer,
    md_code,
    md_rich,
    summary_table,
)


class Severity(IntEnum):
    INFO = 1
    WARNING = 2
    ERROR = 3

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class Issue:
    severity: Severity
    id: str
    message: str
    fix: str


THREAD_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


# --- the checks ---------------------------------------------------------------------


def check(manifest: Manifest, ignore: frozenset[str] = frozenset()) -> list[Issue]:
    """Run every check. Most severe first, then by id."""
    issues = [issue for rule in _RULES for issue in rule(manifest) if issue.id not in ignore]
    return sorted(issues, key=lambda i: (-i.severity, i.id))


def _rosetta(m: Manifest) -> Iterator[Issue]:
    if m.is_rosetta:
        yield Issue(
            Severity.ERROR,
            "rosetta",
            "Python runs under Rosetta (x86_64 emulation on an Apple Silicon Mac). "
            "It's slower, uses different math libraries, and PyTorch can't use the GPU.",
            "Install an arm64 Python (e.g. `uv python install 3.12`) and recreate "
            "the environment with it.",
        )


def _broken_frameworks(m: Manifest) -> Iterator[Issue]:
    for name, fw in sorted(m.frameworks.items()):
        if name in m.run.not_imported:
            continue  # the script didn't use it; nothing was inspected on purpose
        if not fw.build and not fw.determinism and name != "numpy":
            yield Issue(
                Severity.ERROR,
                "framework-import-failed",
                f"{name} {fw.version} is installed but couldn't be inspected: "
                "importing it probably fails or hangs.",
                f'Run `python -c "import {name}"` in this environment to see the error.',
            )


def _mps(m: Manifest) -> Iterator[Issue]:
    torch = _working_torch(m)
    if m.accelerator.backend != "mps" or torch is None or m.is_rosetta:
        return  # Rosetta is reported on its own
    if torch.determinism.get("mps_available") != "true":
        if torch.build.get("mps_built") == "false":
            fix = "Install a PyTorch build with MPS support (any recent arm64 wheel from PyPI)."
        else:
            fix = (
                'Check `python -c "import torch; print(torch.backends.mps.is_available())"`; '
                "MPS needs macOS 12.3 or newer."
            )
        yield Issue(
            Severity.ERROR,
            "mps-unavailable",
            "This Mac has an Apple GPU, but PyTorch can't use it: everything runs on the CPU.",
            fix,
        )
    if m.env.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        yield Issue(
            Severity.WARNING,
            "mps-fallback",
            "PYTORCH_ENABLE_MPS_FALLBACK=1: ops MPS doesn't support silently run on the "
            "CPU, so results and speed differ from a pure-GPU run.",
            "Unset it (`unset PYTORCH_ENABLE_MPS_FALLBACK`) unless a model needs an op MPS lacks.",
        )


def _cuda(m: Manifest) -> Iterator[Issue]:
    torch = _working_torch(m)
    if m.accelerator.backend != "cuda" or torch is None:
        return

    built = torch.build.get("cuda", "none")
    driver = m.accelerator.versions.get("cuda", "")
    if built == "none":
        yield Issue(
            Severity.ERROR,
            "cuda-unavailable",
            "This machine has an NVIDIA GPU, but PyTorch is a CPU-only build.",
            "Install a CUDA build of PyTorch using the selector at https://pytorch.org.",
        )
        return

    if driver and _major(built) > _major(driver):
        yield Issue(
            Severity.ERROR,
            "cuda-driver-too-old",
            f"PyTorch was built for CUDA {built}, but the driver supports only CUDA {driver}.",
            f"Update the NVIDIA driver, or install a PyTorch build for CUDA {_major(driver)}.x.",
        )
    elif torch.determinism.get("cuda_available") == "false":
        yield Issue(
            Severity.ERROR,
            "cuda-unavailable",
            "This machine has an NVIDIA GPU, but PyTorch can't use it.",
            'Check `python -c "import torch; torch.cuda.init()"` for the error, and '
            "that CUDA_VISIBLE_DEVICES isn't hiding the GPUs.",
        )
    elif driver and _version(built) > _version(driver):
        yield Issue(
            Severity.INFO,
            "cuda-minor-compat",
            f"PyTorch's CUDA {built} is newer than the driver's {driver}; it runs through "
            "CUDA minor-version compatibility, which a few features don't support.",
            "Update the NVIDIA driver if you see CUDA errors.",
        )

    if "CUBLAS_WORKSPACE_CONFIG" not in m.env:
        yield Issue(
            Severity.WARNING,
            "cublas-workspace",
            "CUBLAS_WORKSPACE_CONFIG is unset, so cuBLAS results can vary between runs, "
            "and torch.use_deterministic_algorithms(True) raises errors.",
            "export CUBLAS_WORKSPACE_CONFIG=:4096:8",
        )
    if torch.determinism.get("cudnn_benchmark") == "true":
        yield Issue(
            Severity.WARNING,
            "cudnn-benchmark",
            "cuDNN benchmark mode is on by default here: it picks algorithms per run.",
            "torch.backends.cudnn.benchmark = False",
        )
    supports_tf32 = any(_version(d.compute_capability) >= (8, 0) for d in m.accelerator.devices)
    tf32 = [k for k in ("tf32_matmul", "tf32_cudnn") if torch.determinism.get(k) == "true"]
    if supports_tf32 and tf32:
        yield Issue(
            Severity.INFO,
            "tf32",
            f"TF32 is on ({', '.join(tf32)}): faster float32 math with about 3 fewer "
            "significant digits on Ampere and newer GPUs.",
            "torch.backends.cuda.matmul.allow_tf32 = False; "
            "torch.backends.cudnn.allow_tf32 = False",
        )


def _determinism(m: Manifest) -> Iterator[Issue]:
    # A capture sees import-time defaults, which a script may change: INFO.
    # A runtime record sees what the script actually uses: WARNING.
    severity = Severity.WARNING if m.is_runtime else Severity.INFO
    torch = _working_torch(m)
    gpu = m.accelerator.backend in ("cuda", "mps", "rocm")
    if torch is not None and gpu and torch.determinism.get("deterministic_algorithms") == "false":
        yield Issue(
            severity,
            "deterministic-algorithms",
            (
                "Your script doesn't enforce deterministic algorithms"
                if m.is_runtime
                else "PyTorch doesn't enforce deterministic algorithms by default"
            )
            + ", so some GPU ops can give slightly different results on every run.",
            "Call torch.use_deterministic_algorithms(True) at the start of your script.",
        )
    tf = m.frameworks.get("tensorflow") if m.inspected("tensorflow") else None
    if (
        tf is not None
        and m.accelerator.backend == "cuda"
        and tf.determinism.get("op_determinism") == "false"
    ):
        yield Issue(
            severity,
            "tf-op-determinism",
            "TensorFlow op determinism is off"
            + (" in your script." if m.is_runtime else " by default."),
            "Call tf.config.experimental.enable_op_determinism() at the start of your script.",
        )


def _run_details(m: Manifest) -> Iterator[Issue]:
    if not m.is_runtime:
        return
    if "seed" not in m.run.seeds:
        yield Issue(
            Severity.INFO,
            "no-seed",
            "No seed was recorded for this run, so it can't be repeated exactly.",
            "Call reprospec.seed_everything(42) after your imports, or pass "
            "record(seed=...) if you seed some other way.",
        )
    if m.run.git_dirty == "true":
        yield Issue(
            Severity.INFO,
            "uncommitted-changes",
            "The code had uncommitted changes, so the recorded commit doesn't fully "
            "describe what ran.",
            "Commit before important runs.",
        )


def _environment(m: Manifest) -> Iterator[Issue]:
    if "PYTHONHASHSEED" not in m.env:
        yield Issue(
            Severity.INFO,
            "pythonhashseed",
            "PYTHONHASHSEED is unset, so the order of sets can change between runs.",
            "export PYTHONHASHSEED=0",
        )
    if not any(var in m.env for var in THREAD_VARS):
        # Suggest the count PyTorch already uses (on Apple Silicon that's the
        # performance cores only), so pinning locks in today's behavior.
        torch = _working_torch(m)
        threads = torch.determinism.get("num_threads", "") if torch else ""
        if not threads.isdigit():
            threads = str(m.host.cpu.physical_cores or m.host.cpu.logical_cores or 4)
        yield Issue(
            Severity.INFO,
            "threads-unpinned",
            "Thread counts follow the number of cores, so the same code can sum in a "
            "different order on another machine.",
            f"export OMP_NUM_THREADS={threads}  (or any fixed number)",
        )


_RULES = (_rosetta, _broken_frameworks, _mps, _cuda, _determinism, _environment, _run_details)


# --- helpers ------------------------------------------------------------------------


def _working_torch(m: Manifest) -> Framework | None:
    """The torch framework, if it was inspected successfully."""
    torch = m.frameworks.get("torch")
    if not m.inspected("torch") or torch is None or (not torch.build and not torch.determinism):
        return None
    return torch


def _version(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("."):
        if not piece.isdigit():
            break
        parts.append(int(piece))
    return tuple(parts)


def _major(text: str) -> int:
    version = _version(text)
    return version[0] if version else 0


# --- output -------------------------------------------------------------------------


def format_text(issues: list[Issue], subject: str, show_all: bool = False) -> str:
    counts = Counter(i.severity for i in issues)
    shown = [i for i in issues if show_all or i.severity > Severity.INFO]
    hidden = len(issues) - len(shown)

    lines = [f"Checked: {subject}", ""]
    for issue in shown:
        lines.append(f"{issue.severity.name:<8} {issue.id}")
        lines.append(f"{'':<8} {issue.message}")
        lines.append(f"{'':<8} Fix: {issue.fix}")
        lines.append("")

    if not any(i.severity > Severity.INFO for i in issues):
        lines.append("No problems found.")
    if issues:
        summary = ", ".join(
            f"{counts[s]} {s.label}{'' if counts[s] == 1 or s == Severity.INFO else 's'}"
            for s in sorted(Severity, reverse=True)
            if counts[s]
        )
        if hidden:
            summary += f" ({hidden} info hidden; use --all to show)"
        lines.append(f"Summary: {summary}")
    return printable("\n".join(lines)) + "\n"


def format_json(issues: list[Issue], subject: str) -> str:
    counts = Counter(i.severity.label for i in issues)
    data = {
        "subject": subject,
        "counts": {s.label: counts.get(s.label, 0) for s in sorted(Severity, reverse=True)},
        "issues": [
            {"severity": i.severity.label, "id": i.id, "message": i.message, "fix": i.fix}
            for i in issues
        ],
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def format_markdown(issues: list[Issue], manifest: Manifest, label: str) -> str:
    """A report to paste into a GitHub issue: what the environment is, and
    what's wrong with it. Info notes are collapsed."""
    counts = Counter(i.severity for i in issues)
    problems = [i for i in issues if i.severity > Severity.INFO]
    notes = [i for i in issues if i.severity == Severity.INFO]
    lines = ["### Environment report", ""]
    if problems:
        summary = ", ".join(
            f"{counts[s]} {s.label}{'' if counts[s] == 1 else 's'}"
            for s in (Severity.ERROR, Severity.WARNING)
            if counts[s]
        )
        lines.append(f"**{summary}** found by `reprospec doctor`.")
    else:
        lines.append("No problems found by `reprospec doctor`.")
    lines += ["", summary_table([(label, manifest)]), ""]

    def table(rows: list[Issue]) -> list[str]:
        out = ["| Severity | Check | Problem | Fix |", "|---|---|---|---|"]
        for i in rows[:MAX_ROWS]:
            severity = f"**{i.severity.label}**" if i.severity > Severity.INFO else i.severity.label
            out.append(
                f"| {severity} | {md_code(i.id)} | {md_rich(i.message)} | {md_rich(i.fix)} |"
            )
        return out

    if problems:
        lines += ["#### Problems", "", *table(problems), ""]
    if notes:
        lines += [
            "<details>",
            f"<summary>{len(notes)} note{'s' if len(notes) != 1 else ''}</summary>",
            "",
            *table(notes),
            "",
            "</details>",
            "",
        ]
    lines.append(footer("reprospec doctor --format markdown"))
    return "\n".join(lines) + "\n"


def describe(m: Manifest) -> str:
    py = m.python
    return f"{py.executable} (Python {py.version}, {py.arch}, {m.accelerator.backend})"


# --- command line -------------------------------------------------------------------

_LEVELS = {s.label: s for s in Severity}


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "doctor",
        help="check an environment for reproducibility problems",
        description=(
            "Check an ML environment for problems that hurt reproducibility or "
            "speed, each with a one-line fix. Exits 0 if nothing at or above "
            "--fail-on is found, 1 if something is, and 2 on errors."
        ),
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--python",
        metavar="PATH",
        help="interpreter to check (default: the active virtualenv or conda env, "
        "otherwise python3 on your PATH)",
    )
    source.add_argument(
        "--manifest", metavar="FILE", help="check a saved manifest instead of this machine"
    )
    parser.add_argument("-a", "--all", action="store_true", help="also show info-level notes")
    add_format_option(parser)
    parser.add_argument(
        "--ignore",
        metavar="ID",
        action="append",
        default=[],
        help="skip a check by its id (repeatable)",
    )
    parser.add_argument(
        "--fail-on",
        choices=["error", "warning", "info", "never"],
        default="error",
        help="lowest severity that makes the exit code 1 (default: error)",
    )
    parser.set_defaults(handler=run)


def run(args: argparse.Namespace) -> int:
    output = chosen_format(args)
    if output is None:
        print("reprospec: error: --json can't be combined with --format markdown", file=sys.stderr)
        return 2
    try:
        if args.manifest:
            manifest = Manifest.load(args.manifest)
        else:
            manifest, warnings = capture(args.python or default_python())
            for warning in warnings:
                print(f"warning: {warning}", file=sys.stderr)
    except (ManifestError, ProbeError) as e:
        print(f"reprospec: error: {e}", file=sys.stderr)
        return 2

    issues = check(manifest, frozenset(args.ignore))
    subject = args.manifest or describe(manifest)
    if output == "json":
        sys.stdout.write(format_json(issues, subject))
    elif output == "markdown":
        label = file_label(args.manifest) if args.manifest else "This environment"
        sys.stdout.write(format_markdown(issues, manifest, label))
    else:
        sys.stdout.write(format_text(issues, subject, args.all))

    if args.fail_on == "never":
        return 0
    return 1 if any(i.severity >= _LEVELS[args.fail_on] for i in issues) else 0
