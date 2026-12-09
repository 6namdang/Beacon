"""``python -m beacon.server`` / ``beacon-serve``: run the BEACON platform locally."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="beacon-serve",
        description="Serve the BEACON platform (REST API + explorer frontend).",
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="bind address (default: localhost only)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--workspace", default=None,
                   help="where projects, runs and the database live "
                        "(default: ~/.beacon/workspace)")
    p.add_argument("--workers", type=int, default=None,
                   help="concurrent pipeline runs (default: 2)")
    p.add_argument("--allow-network", action="store_true",
                   help="let runs fetch UniProt / AlphaFold annotations")
    p.add_argument("--static", default=None,
                   help="directory holding the built frontend")
    p.add_argument("--reload", action="store_true", help="auto-reload on code changes")
    args = p.parse_args(argv)

    if args.workspace:
        os.environ["BEACON_WORKSPACE"] = str(Path(args.workspace).expanduser().resolve())
    if args.workers:
        os.environ["BEACON_MAX_WORKERS"] = str(args.workers)
    if args.allow_network:
        os.environ["BEACON_ALLOW_NETWORK"] = "1"
    if args.static:
        os.environ["BEACON_STATIC_DIR"] = str(Path(args.static).expanduser().resolve())

    try:
        import uvicorn
    except ImportError:
        print(
            "the server extra is not installed. Install it with:\n"
            "    pip install 'beacon-be[server]'",
            file=sys.stderr,
        )
        return 1

    from .config import get_settings

    # Settings are cached per process; drop anything read before the flags above
    # were applied so a --workspace passed here is the one that takes effect.
    get_settings.cache_clear()
    settings = get_settings()
    # Flushed, so the banner — above all the workspace the data will be written to —
    # is on screen before uvicorn's own logging starts.
    print(f"BEACON workspace : {settings.workspace}", flush=True)
    print(f"API docs         : http://{args.host}:{args.port}/api/docs", flush=True)
    static = Path(settings.static_dir)
    if (static / "index.html").exists():
        print(f"Frontend         : http://{args.host}:{args.port}/", flush=True)
    else:
        print("Frontend         : not built "
              "(cd frontend && npm install && npm run build)", flush=True)
    uvicorn.run("beacon.server.app:app", host=args.host, port=args.port,
                reload=args.reload, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
