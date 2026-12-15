## What does this change?

<!-- One or two sentences. Link the issue it addresses, e.g. "Fixes #12". -->

## Why?

<!-- For a new check or a changed grade, explain why it's right: a link, an example, or a case you hit. -->

## Checklist

- [ ] `uv run ruff format .`, `uv run ruff check .` and `uv run pytest` pass
- [ ] Tests cover the change (for a new check: one case where it fires, one where it stays quiet)
- [ ] `CHANGELOG.md` has a line under `Unreleased`, if users will notice the change
- [ ] The manifest format is unchanged, or the schema version is bumped (see CONTRIBUTING.md)
