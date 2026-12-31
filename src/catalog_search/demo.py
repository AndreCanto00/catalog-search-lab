"""Run the full service locally with one command: private PostgreSQL, index build, API."""

import argparse
import signal
import subprocess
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
    database = settings.artifact_dir.resolve() / "demo-postgres"
    server = pgserver.get_server(  # type: ignore[attr-defined]
        database
    )
    try:
        url = server.get_uri()
        with psycopg.connect(url) as connection:
            migrate(connection)
        registry = Registry(url)
        version = build(
            settings,
            Path("benchmark"),
            Path("results/training/selection.json"),
            adapter_folder=Path("models/random/epoch-3"),
            reranker_file=Path("models/reranker/reranker.safetensors"),
        )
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
        # cleanup() keeps the server if an earlier demo was killed and left its process ID behind.
        if (database / "postmaster.pid").exists():
            pg_ctl = Path(pgserver.__file__).parent / "pginstall/bin/pg_ctl"
            subprocess.run([pg_ctl, "-D", database, "-m", "fast", "stop"], check=True)  # noqa: S603


if __name__ == "__main__":
    main()
