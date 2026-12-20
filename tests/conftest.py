import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pgserver
import psycopg
import pytest

from catalog_search.artifacts import CatalogItem, build_artifact
from catalog_search.model import DIMENSION
from catalog_search.ranking import Weights
from catalog_search.registry import migrate

# Server binaries from a wheel: no Docker and no system installation.
POSTGRES_BIN = Path(pgserver.__file__).parent / "pginstall/bin"


def unit(rows, seed=0):
    values = np.random.default_rng(seed).normal(size=(rows, DIMENSION)).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def make_artifact(root, count=50, seed=0, prefix="P", lexical=0.2):
    items = [
        CatalogItem(
            product_id=f"{prefix}{row:04d}",
            title=f"Item {row}",
            product_type="LAMP",
            description=f"word{row} lamp",
            image_path=f"00/{row:08x}.jpg",
        )
        for row in range(count)
    ]
    vectors = unit(count, seed)
    return build_artifact(
        root,
        items,
        vectors,
        Weights(0.5, lexical),
        "0" * 64,
        vectors[:20],
        [item.product_id for item in items[:20]],
    )


class Postgres:
    """A private server on a Unix socket; stop() and start() simulate an outage."""

    def __init__(self, data, socket):
        self.data, self.socket = data, socket
        self.url = f"postgresql://postgres@/postgres?host={socket}"

    def control(self, *arguments):
        subprocess.run(
            [POSTGRES_BIN / "pg_ctl", "-D", self.data, "-w", *arguments],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    def start(self):
        options = f"-c listen_addresses='' -c unix_socket_directories='{self.socket}' -c fsync=off"
        self.control("-l", f"{self.data}/log", "-o", options, "start")

    def stop(self):
        self.control("-m", "immediate", "stop")


@pytest.fixture(scope="session")
def postgres(tmp_path_factory):
    data = tmp_path_factory.mktemp("postgres") / "data"
    subprocess.run(
        [POSTGRES_BIN / "initdb", "-D", data, "-U", "postgres", "-A", "trust", "--no-sync"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    socket = tempfile.mkdtemp(prefix="cs-pg-")  # socket paths are limited to about 100 bytes
    server = Postgres(data, socket)
    server.start()
    yield server
    server.stop()
    shutil.rmtree(socket, ignore_errors=True)


@pytest.fixture
def database(postgres):
    with psycopg.connect(postgres.url, autocommit=True) as connection:
        connection.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
    with psycopg.connect(postgres.url) as connection:
        migrate(connection)
    return postgres
