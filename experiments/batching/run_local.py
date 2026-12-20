"""Load-test the real service on this machine: each release, with and without batches."""

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pgserver
import psycopg

from catalog_search.cli import promote
from catalog_search.config import Settings
from catalog_search.registry import Registry, migrate

PORT = 8124
out = Path(sys.argv[1])
configurations = [item.split(":") for item in sys.argv[2:]]  # NAME:VERSION:DEVICE:MAX_BATCH
with tempfile.TemporaryDirectory() as folder:
    database = pgserver.get_server(folder)
    url = database.get_uri()
    with psycopg.connect(url) as connection:
        migrate(connection)
    registry = Registry(url)
    for name, version, device, max_batch in configurations:
        if registry.active_version() != version:
            promote(Settings(), registry, version)
        environment = os.environ | {
            "CATALOG_DATABASE_URL": url.replace("@/", "@localhost/"),  # the settings need a host
            "CATALOG_MODEL_DEVICE": device,
            "CATALOG_MAX_BATCH": max_batch,
        }
        serve = ["uv", "run", "catalog-search", "serve", "--port", str(PORT)]
        with (out / f"{name}.log").open("w") as log:
            start = time.perf_counter()
            server = subprocess.Popen(serve, env=environment, stdout=log, stderr=log)  # noqa: S603
            address = f"http://127.0.0.1:{PORT}"
            while True:
                try:
                    if httpx.get(f"{address}/startupz").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert server.poll() is None and time.perf_counter() - start < 30, name
                time.sleep(0.05)
            print(name, "started in", round(time.perf_counter() - start, 1), "s", flush=True)
            load = ["uv", "run", "python", "-m", "catalog_search.evaluation.run_load"]
            load += ["--url", address, "--requests", "150", "--workload", f"local {device}, {name}"]
            subprocess.run([*load, "--output", str(out / f"{name}.json")], check=True)  # noqa: S603
            server.terminate()
            server.wait()
    registry.close()
    database.cleanup()
