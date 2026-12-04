# reprospec

**Tell me why my model gives different numbers on these two machines.**

`reprospec` captures a complete fingerprint of an ML environment: not just the package list, but the layers that actually change results. That includes the accelerator (CUDA on Linux, Metal/MPS on Apple Silicon), framework build details, determinism settings, and the environment variables that quietly change the math. It then explains the differences between two environments, ranked by how likely each one is to matter.

> **Status: early development.** `capture` works; `diff`, `doctor`, and `rebuild` are being built step by step.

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
