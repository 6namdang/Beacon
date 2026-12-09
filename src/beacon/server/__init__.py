"""BEACON server: a FastAPI backend that turns the analysis library into a platform.

Projects hold input files; a run executes :func:`beacon.pipeline.run_pipeline` against
them in a worker thread and persists every output table; the API then serves those
tables to the single-page frontend.
"""

from __future__ import annotations

__all__ = ["create_app", "Settings", "get_settings"]

from .config import Settings, get_settings
from .app import create_app
