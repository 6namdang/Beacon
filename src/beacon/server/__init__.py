"""BEACON server: a FastAPI backend that turns the analysis library into a platform.

Projects hold input files; a run executes :func:`beacon.pipeline.run_pipeline` against
them in a worker thread and persists every output table; the API then serves those
tables to the single-page frontend.
"""

from __future__ import annotations

__all__ = ["create_app", "Settings", "get_settings"]

from .config import Settings, get_settings


def __getattr__(name: str):
    """Resolve :func:`create_app` lazily.

    Importing ``.app`` here would build the application — and so read the settings —
    at package import time. ``beacon-serve`` lives inside this package, so that
    happens before its argument parsing has had a chance to put ``--workspace`` and
    its siblings into the environment, and the flags would be silently ignored.
    """
    if name == "create_app":
        from .app import create_app as _create_app

        return _create_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
