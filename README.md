# reprospec

**Tell me why my model gives different numbers on these two machines.**

`reprospec` captures a complete fingerprint of an ML environment: not just the package list, but the layers that actually change results. That includes the accelerator (CUDA on Linux, Metal/MPS on Apple Silicon), framework build details, determinism settings, and the environment variables that quietly change the math. It then explains the differences between two environments, ranked by how likely each one is to matter.

> **Status: early development.** `capture`, `diff` and `doctor` work; `rebuild` is next.

## Usage

Record an environment as a manifest:

```sh
reprospec capture -o my-mac.json
```

By default reprospec inspects the active virtualenv or conda environment, or `python3` on your PATH. To inspect a specific interpreter:

```sh
reprospec capture --python ~/ml/.venv/bin/python -o ml.json
```

A short summary of what was found goes to stderr. Without `-o`, the manifest is printed to stdout, so it can be piped. Your home folder is recorded as `~`, so manifests don't reveal your username.

Compare two environments:

```sh
reprospec diff good-run.json bad-run.json
```

```
CRITICAL  accelerator.backend: mps -> cuda
          Different accelerator: GPU kernels differ, so results won't match exactly.
HIGH      frameworks.numpy.build.blas: accelerate -> openblas
          Different math library: results can differ in the last digits.
...
Summary: 5 critical, 10 high, 4 medium, 3 low (3 low hidden; use --all to show)
```

Each difference is graded critical, high, medium or low by how likely it is to change results, with a one-line reason. Low-impact differences (most package updates) are hidden unless you pass `--all`; `--json` prints machine-readable output.

`diff` exits with 0 if nothing at or above `--fail-on` (default `high`) differs, 1 if something does, and 2 on errors, so it works as a CI check:

```sh
reprospec diff reference.json current.json --fail-on critical
```

Check one environment for problems:

```sh
reprospec doctor                        # this environment
reprospec doctor --manifest saved.json  # a saved manifest
```

```
ERROR    rosetta
         Python runs under Rosetta (x86_64 emulation on an Apple Silicon Mac). ...
         Fix: Install an arm64 Python (e.g. `uv python install 3.12`) and recreate the environment with it.
```

`doctor` looks for problems like PyTorch not using the GPU (Apple MPS or NVIDIA CUDA), Python running under Rosetta, a CUDA driver too old for PyTorch, MPS fallback to the CPU, and missing determinism settings. Each issue has an id, a severity (error, warning or info) and a one-line fix. Info notes are hidden unless you pass `--all`; `--ignore ID` skips a check, and `--fail-on` sets which severity makes it exit with 1 (default `error`).

Framework settings are recorded as they are right after import, so a script that changes them (for example with `torch.use_deterministic_algorithms(True)`) may already be fine. Checks on those settings are info only.

## Platforms

- macOS on Apple Silicon (MPS)
- Linux (CUDA, or CPU-only)

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync                     # create .venv and install dev tools
uv run reprospec --version  # run the CLI
uv run pytest               # run tests
uv run ruff check .         # lint
uv run ruff format .        # format
```

## License

MIT. See [LICENSE](LICENSE).
