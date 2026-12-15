# Security policy

## Supported versions

Security fixes go into the latest release. reprospec is young and has no long-term-support branches, so please upgrade to the newest version before reporting.

| Version | Supported |
|---|---|
| 0.2.x (latest) | Yes |
| Older | No |

## Reporting a vulnerability

**Please don't open a public issue for a security problem.** Report it privately through GitHub instead:

1. Open the repository's [Security tab](https://github.com/aniru-dh21/reprospec/security).
2. Click **Report a vulnerability**.

Only the maintainer sees the report. Please include what you found, how to reproduce it, and what an attacker could do with it.

reprospec has a single maintainer, working on it in their own time. The aim is to acknowledge a report within 7 days and agree on a fix and a disclosure date with you. You're welcome to be credited in the release notes.

## What reprospec does, and what it trusts

Knowing these helps you judge whether something is a vulnerability.

**Inspecting an environment runs code from it.** `reprospec capture` and `reprospec doctor` start the target Python interpreter and import its frameworks (NumPy, PyTorch, TensorFlow, JAX) to read their settings. Importing a package runs its code, and Python also runs `.pth` files in `site-packages` on startup. So only inspect environments you'd trust enough to run `python` in. That is expected behavior, not a vulnerability.

**It runs system tools.** To describe the machine, reprospec runs tools found on your `PATH`: `sysctl`, `sw_vers` and `system_profiler` on macOS; `lscpu`, `nvidia-smi` and `nvcc` on Linux; and `git` for runtime records. It never runs them through a shell.

**Manifests are data.** Manifest files are read with Python's `json` module and are never executed, so `diff` and `doctor` on a manifest from someone else don't run its contents. Values from a manifest are printed with terminal control characters replaced, so a crafted file can't rewrite the report on your screen. If you find a way around either, please report it.

**Manifests can describe your setup.** A manifest records your hardware, packages, framework settings, and the values of a fixed list of environment variables that affect results (thread counts and determinism switches, never secrets). It records your home folder as `~` and stores no hostname. Still, review a manifest before you publish it, for example in a bug report.

**The GitHub Action** runs with your workflow's permissions and doesn't need a token. As with any third-party action, you can pin it to a full commit SHA instead of a tag:

```yaml
- uses: aniru-dh21/reprospec@<commit-sha>  # v0.2.0
```