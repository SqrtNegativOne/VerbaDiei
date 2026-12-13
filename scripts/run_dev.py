"""Local development launcher for the VerbaDiei FastAPI backend.

Ensures `data/catalog.sqlite` exists (generating the deterministic seed catalog
if missing) and starts `uvicorn verbadiei.api.app:app`.

Usage:
    uv run python scripts/run_dev.py
    uv run python scripts/run_dev.py --port 8000 --reload
"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from verbadiei.config import load_config
from verbadiei.db.seed_catalog import build_seed_catalog


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run VerbaDiei local backend server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload for development",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    cfg.ensure_directories()
    if not cfg.catalog_db_path.exists():
        counts = build_seed_catalog(cfg.catalog_db_path)
        print(f"Generated seed catalog at {cfg.catalog_db_path}: {counts}")

    uvicorn.run(
        "verbadiei.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
