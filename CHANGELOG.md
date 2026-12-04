# Changelog

## 0.1.0

First release.

- `capture` records an ML environment as a JSON manifest: OS, CPU and C library; the GPU backend (Apple MPS, NVIDIA CUDA, AMD ROCm) with device and driver details; the Python interpreter, including Rosetta detection on Apple Silicon; installed packages; PyTorch, TensorFlow, JAX and NumPy build and determinism settings; and the environment variables that affect results. It works on macOS and Linux, needs nothing installed in the inspected environment, and records the home folder as `~`.
- `diff` compares two manifests and grades each difference as critical, high, medium or low, with a reason. It can print JSON and works as a CI check through its exit code.
- `doctor` checks one environment for problems such as PyTorch not using the GPU, Python under Rosetta, a CUDA driver too old for PyTorch, MPS fallback to the CPU, and missing determinism settings, each with a fix.


## 0.1.1

- Fix the author name in the package details.
- `doctor` now suggests the thread count PyTorch actually uses when pinning
  OMP_NUM_THREADS (on Apple Silicon, the performance cores only).
- The release workflow attaches files to a GitHub release that was created on
  github.com, instead of failing.