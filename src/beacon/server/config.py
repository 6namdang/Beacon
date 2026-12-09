"""Server configuration: where the workspace lives and how runs behave."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _default_workspace() -> Path:
    env = os.environ.get("BEACON_WORKSPACE")
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".beacon" / "workspace").resolve()


@dataclass
class Settings:
    """Runtime settings, overridable by environment variables."""

    workspace: Path = field(default_factory=_default_workspace)
    #: Maximum upload size per file. Tiling libraries and screen tables are small;
    #: genome FASTA is the one input that can be large.
    max_upload_bytes: int = int(os.environ.get("BEACON_MAX_UPLOAD", 2 * 1024**3))
    #: Concurrent pipeline runs. Runs are CPU-bound and release the GIL only in
    #: numpy, so the default is deliberately small.
    max_workers: int = int(os.environ.get("BEACON_MAX_WORKERS", 2))
    #: Allow the pipeline to reach UniProt / AlphaFold when a run asks for it.
    allow_network: bool = _env_bool("BEACON_ALLOW_NETWORK", False)
    cors_origins: List[str] = field(
        default_factory=lambda: [
            o for o in os.environ.get(
                "BEACON_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            ).split(",") if o.strip()
        ]
    )
    #: Directory holding the built frontend; served at / when it exists.
    static_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("BEACON_STATIC_DIR", Path(__file__).parent / "static")
        ).resolve()
    )

    @property
    def db_path(self) -> Path:
        return self.workspace / "beacon.db"

    @property
    def projects_dir(self) -> Path:
        return self.workspace / "projects"

    @property
    def cache_dir(self) -> Path:
        return self.workspace / "cache"

    def ensure(self) -> "Settings":
        for p in (self.workspace, self.projects_dir, self.cache_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings().ensure()
