"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from .config import Settings, get_settings
from .db import init_engine
from .jobs import shutdown as shutdown_jobs

log = logging.getLogger("beacon.server")

DESCRIPTION = """
Backend for the BEACON platform: base-editor tiling libraries and screen readouts
mapped onto protein sequence, structure and annotation, aggregated across screens,
and served to the explorer frontend.
"""


@asynccontextmanager
async def _lifespan(app: FastAPI):
    settings: Settings = get_settings()
    settings.ensure()
    init_engine()
    log.info("BEACON workspace at %s", settings.workspace)
    yield
    shutdown_jobs(wait=False)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="BEACON API",
        version=__version__,
        description=DESCRIPTION,
        lifespan=_lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["X-Structure-Format", "Content-Disposition"],
        )

    from .routers import demo, meta, projects, results, runs

    for r in (meta.router, projects.router, runs.router, results.router, demo.router):
        app.include_router(r, prefix="/api")

    @app.exception_handler(ValueError)
    async def _value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    # ---- frontend ---------------------------------------------------------
    static = Path(settings.static_dir)
    if static.exists() and (static / "index.html").exists():
        assets = static / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def spa(full_path: str):
            """Serve built files, falling back to index.html for client-side routes."""
            if full_path.startswith("api/"):
                return JSONResponse(status_code=404, content={"detail": "not found"})
            candidate = (static / full_path).resolve()
            if full_path and static in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(static / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        async def no_frontend():
            return JSONResponse(
                {
                    "message": "BEACON API is running; the frontend bundle is not built.",
                    "build": "cd frontend && npm install && npm run build",
                    "docs": "/api/docs",
                }
            )

    return app


app = create_app()
