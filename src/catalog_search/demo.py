"""Run the full service locally with one command: private PostgreSQL, index build, API."""

import argparse
import signal
import sys
from pathlib import Path

import pgserver
import psycopg
import uvicorn
from pydantic import SecretStr

from catalog_search.app import create_app
from catalog_search.cli import build, promote
from catalog_search.config import Settings
from catalog_search.registry import Registry, migrate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    options = parser.parse_args()
    settings = Settings()
    # uvicorn re-raises SIGTERM after its shutdown; exit normally so that PostgreSQL stops too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    server = pgserver.get_server(  # type: ignore[attr-defined]
        settings.artifact_dir.resolve() / "demo-postgres"
    )
    try:
        url = server.get_uri()
        with psycopg.connect(url) as connection:
            migrate(connection)
        registry = Registry(url)
        version = build(settings, Path("benchmark"), Path("results/learned_validation.json"), None)
        if registry.active_version() != version:
            promote(settings, registry, version)
        registry.close()
        settings = settings.model_copy(
            update={
                "database_url": SecretStr(url),
                "images_dir": settings.data_dir / "abo/images/small",
            }
        )
        print(f"Serving on http://127.0.0.1:{options.port}", flush=True)
        uvicorn.run(create_app(settings), host="127.0.0.1", port=options.port, access_log=False)
    finally:
        server.cleanup()


if __name__ == "__main__":
    main()
