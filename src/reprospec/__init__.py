"""reprospec: capture, compare, and lint ML environments.

From inside a script:

    import reprospec
    reprospec.seed_everything(42)
    reprospec.record("run.json", data="data/train.csv")
"""

__version__ = "0.2.0"

# Imported after __version__: these modules read it.
from reprospec.runtime import record, seed_everything  # noqa: E402

__all__ = ["__version__", "record", "seed_everything"]
