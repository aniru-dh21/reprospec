# Changelog

## Unreleased

- Added a contributing guide, a code of conduct, a security policy, and issue and pull
  request templates.
- `diff` and `doctor` replace terminal control characters in values from a manifest, so a
  crafted manifest can't rewrite what a report shows.

## 0.2.0

- New: `reprospec.record()` records the environment from inside a running script, so it
  sees the framework settings the script actually uses. It also records the git commit
  (and uncommitted changes), seeds, a SHA-256 fingerprint of data files or folders, and
  free-form notes.
- New: `reprospec.seed_everything()` seeds Python's random, NumPy, and PyTorch and
  TensorFlow if imported, and remembers the seed for `record()`.
- `diff` compares the new run details: different data is critical; a different seed or
  commit is high; uncommitted changes are medium.
- `doctor` reports determinism settings in runtime records as warnings rather than info,
  and notes runs without a seed or with uncommitted changes.
- Manifest schema 1.1 adds an optional `run` section. reprospec 0.1 reads 1.1 files and
  ignores that section; plain captures are unchanged.

## 0.1.1

- Fix the author name in the package details.
- `doctor` now suggests the thread count PyTorch actually uses when pinning
  OMP_NUM_THREADS (on Apple Silicon, the performance cores only).
- The release workflow attaches files to a GitHub release that was created on
  github.com, instead of failing.

## 0.1.0

First release.

- `capture` records an ML environment as a JSON manifest: OS, CPU and C library; the GPU backend (Apple MPS, NVIDIA CUDA, AMD ROCm) with device and driver details; the Python interpreter, including Rosetta detection on Apple Silicon; installed packages; PyTorch, TensorFlow, JAX and NumPy build and determinism settings; and the environment variables that affect results. It works on macOS and Linux, needs nothing installed in the inspected environment, and records the home folder as `~`.
- `diff` compares two manifests and grades each difference as critical, high, medium or low, with a reason. It can print JSON and works as a CI check through its exit code.
- `doctor` checks one environment for problems such as PyTorch not using the GPU, Python under Rosetta, a CUDA driver too old for PyTorch, MPS fallback to the CPU, and missing determinism settings, each with a fix.
