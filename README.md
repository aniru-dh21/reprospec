# reprospec

[![CI](https://github.com/aniru-dh21/reprospec/actions/workflows/ci.yml/badge.svg)](https://github.com/aniru-dh21/reprospec/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/reprospec)](https://pypi.org/project/reprospec/)
[![Python versions](https://img.shields.io/pypi/pyversions/reprospec)](https://pypi.org/project/reprospec/)
[![License: MIT](https://img.shields.io/pypi/l/reprospec)](https://github.com/aniru-dh21/reprospec/blob/main/LICENSE)

**Find out why your ML model gives different numbers on two machines.**

Your model trains fine on your laptop and drifts on the cluster. Same code, same `requirements.txt`, different results. The cause is usually below the package list: a different GPU backend, a PyTorch build for another CUDA version, TF32 switched on, NumPy using a different math library, or an environment variable nobody remembers setting.

`reprospec` records those layers in one file, compares two of them, and tells you which differences matter.

- **`capture`** records an environment: hardware, GPU (Apple MPS, NVIDIA CUDA, AMD ROCm), Python, packages, PyTorch/TensorFlow/JAX/NumPy build and determinism settings, and the environment variables that change results.
- **`diff`** compares two captures and ranks every difference by how likely it is to change results, with a one-line reason each.
- **`record()`** does the same from inside your training script, so it sees the settings your script actually uses, plus the git commit, seeds and a fingerprint of your data.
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

### From inside a script

`capture` inspects an environment from outside, so it sees each framework's settings as they are right after import. To record what your script actually uses, call `record()` from the script. This needs reprospec installed in that environment (`pip install reprospec`; it has no dependencies).

```python
import torch
import reprospec

reprospec.seed_everything(42)  # seeds random, NumPy and PyTorch, and remembers the seed
torch.backends.cudnn.benchmark = False  # ...your setup...

reprospec.record("run.json", data="data/train.csv", notes={"lr": 3e-4})
```

On top of everything `capture` records, a record includes:

- **The settings your script set**, such as deterministic algorithms, cuDNN benchmark mode and TF32
- **Seeds:** the one from `seed_everything()` (or `record(seed=...)`), and PyTorch's `torch.initial_seed()`
- **Code:** the git commit, and whether there were uncommitted changes to tracked files
- **Data:** a SHA-256 fingerprint of each file or folder passed as `data`. Hashing reads every byte, so it takes about a second per gigabyte.
- **Notes:** anything you pass as `notes`

Records work with `diff` and `doctor` like any manifest. `diff` treats different data as critical and a different seed or commit as high. `doctor` reports determinism settings as warnings instead of info, because they're your script's choices, not defaults.

Frameworks that are installed but that your script never imported are not imported by `record()` either, because that could be slow or claim GPU memory. Their versions are recorded, but their settings aren't.

### In GitHub Actions

Add a step after installing your dependencies. It records the job's environment, runs `doctor`, and compares the result with a reference manifest from a known-good run:

```yaml
- uses: actions/setup-python@v7
  with:
    python-version: "3.12"
- run: pip install -r requirements.txt

- uses: aniru-dh21/reprospec@v0.2.0
  with:
    reference: .reprospec/reference.json
```

Both reports appear in the run's job summary. The step fails on `doctor` errors and on critical differences from the reference.

To create the reference, run the step once without `reference`, save its manifest, and commit it:

```yaml
- uses: aniru-dh21/reprospec@v0.2.0
- uses: actions/upload-artifact@v7
  with:
    name: reprospec
    path: reprospec.json
```

Download the `reprospec` artifact from that run and commit it as `.reprospec/reference.json`. Capture the reference on the same kind of runner the check will run on: a manifest from your laptop differs from any CI runner in ways that matter.

| Input | Default | |
|---|---|---|
| `reference` | (none) | Manifest to compare against; without it, nothing is compared |
| `fail-on` | `critical` | Lowest difference that fails the job: `critical`, `high`, `medium`, `low` or `never` |
| `doctor` | `true` | Run `doctor` on the environment |
| `doctor-fail-on` | `error` | Lowest doctor severity that fails the job: `error`, `warning`, `info` or `never` |
| `python` | (auto) | Interpreter to inspect; by default the active virtualenv or conda env, otherwise `python3` on PATH |
| `output` | `reprospec.json` | Where to write the manifest |

Outputs: `manifest` (its path) and `diff` (`same`, `different` or `skipped`). The action installs reprospec from its own tag into a private virtualenv, so it doesn't change the environment it inspects.

## Platforms

- macOS on Apple Silicon (MPS) and Intel Macs
- Linux with NVIDIA CUDA, AMD ROCm, or CPU only

Python 3.9 or newer, for both reprospec and the environments it inspects.

## Limitations

- `capture` records framework settings such as `torch.backends.cudnn.benchmark` as they are right after import. Use `record()` from your script to see the values it actually uses.
- For AMD GPUs, only the ROCm version is recorded, not the device details yet.
- reprospec explains differences; it doesn't recreate environments yet.

## Contributing

Contributions are welcome, especially new `doctor` checks and `diff` grading based on problems you've actually hit. The [contributing guide](https://github.com/aniru-dh21/reprospec/blob/main/CONTRIBUTING.md) covers setup, how the code is organized, and how to add a check. To get started:

```sh
git clone https://github.com/aniru-dh21/reprospec
cd reprospec
uv sync
uv run pytest
```

Please follow the [code of conduct](https://github.com/aniru-dh21/reprospec/blob/main/CODE_OF_CONDUCT.md), and report security problems privately as described in the [security policy](https://github.com/aniru-dh21/reprospec/blob/main/SECURITY.md).

## License

MIT