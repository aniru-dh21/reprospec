# Contributing to reprospec

Thanks for helping! reprospec gets better mostly through people who hit a real reproducibility problem and teach the tool to recognize it. You don't need to know the whole codebase for that.

By taking part, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, follow the [security policy](SECURITY.md) instead of opening an issue.

## Ways to help

- **Report a bug.** Attach the output of the command that went wrong and, if you can, a manifest (`reprospec capture -o env.json`; check what it contains before you share it).
- **Suggest a check.** If something in an environment changed your results and reprospec didn't flag it, or graded it wrongly, open a "Suggest a check" issue. Real cases are the most valuable input this project gets.
- **Add a `doctor` check or adjust `diff`'s grading.** These are small, self-contained changes. See the guides below.
- **Improve platform support,** for example ROCm device details or Windows.
- **Improve the docs.** If something was confusing, it will be for the next person too.

Issues labeled [`good first issue`](https://github.com/aniru-dh21/reprospec/labels/good%20first%20issue) are a good place to start. For anything bigger than a small fix, please open an issue first, so we can agree on the approach before you put in the time.

## Setting up

You need [uv](https://docs.astral.sh/uv/) and git.

```sh
git clone https://github.com/<you>/reprospec   # your fork
cd reprospec
uv sync                                         # creates .venv with Python and the dev tools
uv run reprospec --version
```

Before you push, run the same checks as CI:

```sh
uv run ruff format .     # formats the code (and the Python in README examples)
uv run ruff check .      # lint
uv run pytest            # tests; a few seconds
```

CI runs these on Linux and macOS with Python 3.9 and 3.13, and also tests the GitHub Action.

## How the code is organized

```
src/reprospec/
├── manifest.py        the manifest format: dataclasses, loading, saving, schema version
├── probes/            reading facts from a machine
│   ├── system.py      the only place that runs commands or reads files (see "Testing")
│   ├── host.py        OS, CPU, architecture, C library
│   ├── accelerator.py GPU backend: Apple MPS, NVIDIA CUDA, AMD ROCm
│   ├── python_env.py  runs _inside.py in the target interpreter
│   └── _inside.py     runs INSIDE the inspected environment
├── capture.py         the capture command: runs the probes, builds a manifest
├── runtime.py         record() and seed_everything(), for use inside scripts
├── diff.py            the diff command: compares manifests, grades differences
├── doctor.py          the doctor command: checks one manifest for problems
└── cli.py             argument parsing; each command module adds its own parser
action.yml, scripts/   the GitHub Action
tests/                 one test file per module; tests/data has example manifests
```

## Ground rules

These keep reprospec usable everywhere it's needed. Reviews check them.

1. **No runtime dependencies.** reprospec is installed into ML environments and inspects them, so it must not add or require anything there. Development tools go in the `dev` dependency group.
2. **`_inside.py` uses only the standard library** and must run on Python 3.8 and later. It runs in whatever environment the user points reprospec at. A test checks its imports.
3. **Probes never crash.** A missing tool or file is normal on some machine; record nothing for that field and move on. All system access goes through `System`.
4. **The manifest format is a contract.** Adding an optional field is a minor schema change (bump `SCHEMA_VERSION` from 1.1 to 1.2); renaming or removing one is a major change and needs an issue first. Old files must keep loading.
5. **Privacy.** Never record hostnames, usernames or secrets. Paths go through `tidy_path`, and environment variables are recorded only from an explicit list.
6. **Explain, don't just report.** Every `diff` finding and `doctor` issue has a one-line reason, and every `doctor` issue has a fix. Write them for someone who doesn't know the term yet.

## Adding a `doctor` check

Checks live in `src/reprospec/doctor.py`. Each is a function that takes a manifest and yields `Issue`s:

```python
def _my_check(m: Manifest) -> Iterator[Issue]:
    if <problem>:
        yield Issue(
            Severity.WARNING,                 # see below
            "my-check",                        # stable id, used by --ignore
            "What is wrong and why it matters.",
            "The one-line fix.",
        )
```

Add it to `_RULES`, then add tests to `tests/test_doctor.py`: one where it fires, and one similar case where it must stay quiet. The quiet case matters just as much. For example, CUDA-only settings must not fire on a Mac.

Choosing a severity:

- **ERROR:** results or speed are badly wrong, e.g. the GPU isn't used at all.
- **WARNING:** a known source of run-to-run differences.
- **INFO:** worth knowing, and often fine.

Framework settings in a plain capture are import-time defaults that the user's script may change, so checks on them should be INFO, rising to WARNING for runtime records (`m.is_runtime`). See `_determinism` for an example.

Ids are part of the interface: people put them in `--ignore`. Don't rename one without a good reason.

## Changing `diff`'s grading

Grades live in `src/reprospec/diff.py`. Common changes:

- **A package that changes numerical results:** add it to `NUMERIC_PACKAGES`.
- **An environment variable that changes results:** add it to `COMPUTATION_ENV_VARS` in `probes/_inside.py` *and* to `ENV_IMPACT` in `diff.py`, with a note in `_ENV_SPECIFIC_NOTES` if its effect isn't obvious. A test fails if a recorded variable has no grade.
- **A different grade for an existing field:** find its `add(...)` call in the matching `_host`, `_accelerator`, `_frameworks`, ... function.

Please say in the pull request why the grade is right, with a link or an example where possible. Grades are judgment calls, and the reasoning is what reviewers check.

## Testing

Tests must be fast and run anywhere, so probes take a `System`, and tests pass a `FakeSystem` (in `tests/fakes.py`) that replays recorded command output and files:

```python
system = FakeSystem(
    "darwin",
    machine="arm64",
    commands={("sysctl", "-n", "hw.optional.arm64"): "1"},
    files={"/etc/os-release": 'NAME="Ubuntu"\n'},
)
host = probe_host(system)
```

This is how the macOS code is tested on Linux and the other way round. When you fix a platform bug, copy the real output into the test (with personal details removed), as `tests/test_accelerator.py` does for an M1's `system_profiler` output.

A few tests run against the real machine and are marked with `skipif` for their platform. Keep those few: they're slow on some machines.

## Pull requests

- Keep each pull request to one change. Small ones get reviewed faster.
- Add or update tests, and run the checks above.
- Add a line to the `Unreleased` section of `CHANGELOG.md` for anything a user would notice.
- Fill in the pull request template.

By contributing, you agree that your contributions are licensed under the project's [MIT License](LICENSE).

## Releasing (maintainers)

1. Set the version in `src/reprospec/__init__.py`, and rename `Unreleased` in `CHANGELOG.md` to that version.
2. Commit and push, and wait for CI to pass.
3. Rehearse: in Actions, open **Release** and click **Run workflow**. This publishes to TestPyPI.
4. Tag: `git tag vX.Y.Z && git push origin vX.Y.Z`. This tests, publishes to PyPI and creates the GitHub release.
