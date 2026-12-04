# reprospec

**Find out why your ML model gives different numbers on two machines.**

Your model trains fine on your laptop and drifts on the cluster. Same code, same `requirements.txt`, different results. The cause is usually below the package list: a different GPU backend, a PyTorch build for another CUDA version, TF32 switched on, NumPy using a different math library, or an environment variable nobody remembers setting.

`reprospec` records those layers in one file, compares two of them, and tells you which differences matter.

- **`capture`** records an environment: hardware, GPU (Apple MPS, NVIDIA CUDA, AMD ROCm), Python, packages, PyTorch/TensorFlow/JAX/NumPy build and determinism settings, and the environment variables that change results.
- **`diff`** compares two captures and ranks every difference by how likely it is to change results, with a one-line reason each.
- **`doctor`** checks one environment for problems, such as PyTorch not using your GPU or Python running under Rosetta, with a one-line fix each.

It has no dependencies, and it doesn't need to be installed in the environment it inspects.

## Install

```sh
uv tool install reprospec     # or: pipx install reprospec
```

`pip install reprospec` works too. Installing it as a tool keeps it out of your ML environments, and it can still inspect any of them.

## Quick start

Record the environment on each machine:

```sh
reprospec capture -o laptop.json      # on your laptop
reprospec capture -o cluster.json     # on the cluster
```

Then compare them:

```sh
reprospec diff laptop.json cluster.json
```

```
Reference: laptop.json
Compared:  cluster.json

CRITICAL  accelerator.backend: mps -> cuda
          Different accelerator: GPU kernels differ, so results won't match exactly.
CRITICAL  frameworks.torch.version: 2.5.1 -> 2.5.1+cu124
          Same release, different build (default vs cu124).
HIGH      frameworks.numpy.build.blas: accelerate -> openblas
          Different math library: results can differ in the last digits.
HIGH      frameworks.torch.deterministic_algorithms: false -> true
          Deterministic-algorithm enforcement differs.
MEDIUM    env.OMP_NUM_THREADS: (unset) -> 8
          Thread count differs: parallel sums can add up in a different order.
...
Summary: 5 critical, 10 high, 4 medium, 3 low (3 low hidden; use --all to show)
```

Or check one environment for problems:

```sh
reprospec doctor
```

```
Checked: ~/ml/.venv/bin/python (Python 3.12.7, x86_64, mps)

ERROR    rosetta
         Python runs under Rosetta (x86_64 emulation on an Apple Silicon Mac). It's slower,
         uses different math libraries, and PyTorch can't use the GPU.
         Fix: Install an arm64 Python (e.g. `uv python install 3.12`) and recreate the
         environment with it.

Summary: 1 error, 2 info (2 info hidden; use --all to show)
```

## Commands

### capture

```sh
reprospec capture [--python PATH] [-o FILE] [-q]
```

Inspects the active virtualenv or conda environment, or `python3` on your PATH. Use `--python` to inspect a specific interpreter. A short summary goes to stderr; the manifest goes to `FILE`, or to stdout without `-o`.

A manifest is a plain, sorted JSON file that's easy to read and to commit next to an experiment. Your home folder is recorded as `~`, and no hostname is stored, so it doesn't reveal your username.

### diff

```sh
reprospec diff REFERENCE TEST [--all] [--json] [--fail-on LEVEL]
```

Grades every difference:

| Level | Examples |
|---|---|
| critical | GPU backend; PyTorch/TensorFlow/JAX version or CUDA build; GPU usable in only one environment |
| high | determinism and TF32 settings; NumPy's math library; Python minor version or Rosetta; macOS version on MPS; numerically sensitive packages like `transformers` or `scipy` |
| medium | drivers, CPU model, C library, thread counts |
| low | other packages, OS version |

Low-impact differences are hidden unless you pass `--all`. Exit code: 0 if nothing at or above `--fail-on` (default `high`) differs, 1 if something does, 2 on errors. That makes it usable as a CI check:

```sh
reprospec capture -o current.json
reprospec diff reference.json current.json --fail-on critical
```

### doctor

```sh
reprospec doctor [--python PATH | --manifest FILE] [--all] [--json] [--ignore ID] [--fail-on LEVEL]
```

Checks for, among others:

- PyTorch not using the GPU: Apple MPS unavailable, a CPU-only build on an NVIDIA machine, or a CUDA driver too old for PyTorch
- Python running under Rosetta on Apple Silicon
- A framework that fails to import
- `PYTORCH_ENABLE_MPS_FALLBACK` silently running ops on the CPU
- Determinism settings: `CUBLAS_WORKSPACE_CONFIG`, cuDNN benchmark mode, TF32, deterministic algorithms, `PYTHONHASHSEED`, thread counts

Each issue is an error, a warning or info, and has an id you can pass to `--ignore`. Info notes are hidden unless you pass `--all`. Exit code: 1 if anything at or above `--fail-on` (default `error`) is found.

## Platforms

- macOS on Apple Silicon (MPS) and Intel Macs
- Linux with NVIDIA CUDA, AMD ROCm, or CPU only

Python 3.9 or newer, for both reprospec and the environments it inspects.

## Limitations

- Framework settings such as `torch.backends.cudnn.benchmark` are recorded as they are right after import. If your training script changes them, the manifest won't show it, which is why `doctor` only reports them as info.
- For AMD GPUs, only the ROCm version is recorded, not the device details yet.
- reprospec explains differences; it doesn't recreate environments yet.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync                     # create .venv and install dev tools
uv run reprospec --version  # run the CLI
uv run pytest               # run tests
uv run ruff check .         # lint
uv run ruff format .        # format
```

### Releasing

1. Update the version in `src/reprospec/__init__.py` and add an entry to `CHANGELOG.md`.
2. Optional rehearsal: in GitHub, open Actions, then Release, then "Run workflow". This publishes to TestPyPI.
3. Tag and push: `git tag v0.1.0 && git push origin v0.1.0`. This runs the tests, publishes to PyPI and creates a GitHub release.

## License

MIT
