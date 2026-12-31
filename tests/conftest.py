import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pgserver
import psycopg
import pytest
from PIL import Image
from safetensors.numpy import save

from catalog_search.artifacts import CatalogItem, Evaluation, build_artifact
from catalog_search.model import DIMENSION
from catalog_search.ranking import Weights
from catalog_search.registry import migrate
from catalog_search.rerank import SHAPES

# Server binaries from a wheel: no Docker and no system installation.
POSTGRES_BIN = Path(pgserver.__file__).parent / "pginstall/bin"


def unit(rows, seed=0):
    values = np.random.default_rng(seed).normal(size=(rows, DIMENSION)).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def png(product, size=(8, 8)):
    """A photo of one color; the fake encoder reads the product number from its red value."""
    buffer = io.BytesIO()
    Image.new("RGB", size, (product, 0, 0)).save(buffer, "PNG")
    return buffer.getvalue()


def reversing_reranker():
    """Weights of two equal networks that put the lowest search score first."""
    weights = {name: np.zeros((2, *shape), np.float32) for name, shape in SHAPES.items()}
    for name in ("spread", "photo.bias", "text.bias", "decide.0.weight"):
        weights[name][:] = 1
    weights["decide.2.weight"][:, 0, 0] = -1  # the first input is the search score
    weights["decide.2.bias"][:, 0] = 50  # keeps GELU in its linear part
    weights["decide.5.weight"][:, 0, 0] = 1
    weights["decide.5.bias"][:] = -50
    return save(weights)


def make_artifact(
    root,
    count=50,
    seed=0,
    name="Item",
    lexical=0.2,
    adapter=None,
    queries=None,
    exported=None,
    reranker=None,
):
    """`queries` are the evaluation vectors; by default each query equals its product's vector."""
    items = [
        CatalogItem(
            product_id=f"P{row:04d}",
            title=f"{name} {row}",
            product_type="LAMP",
            description=f"word{row} lamp",
            image_path=f"00/{row:08x}.jpg",
        )
        for row in range(count)
    ]
    vectors = unit(count, seed)
    queries = vectors if queries is None else queries
    return build_artifact(
        root,
        items,
        vectors,
        Weights(0.5, lexical),
        "0" * 64,
        vectors[:20],
        [item.product_id for item in items[:20]],
        Evaluation(
            product_ids=np.array([item.product_id for item in items]),
            titles=np.array([f"{row} lamp" for row in range(count)]),
            titles_other=np.array(["" if row % 2 else f"{row} lampada" for row in range(count)]),
            title_vectors=queries,
            title_other_vectors=queries,
            photo_vectors=queries,
            first_photo=np.frombuffer(png(0), np.uint8),
        ),
        adapter,
        exported,
        reranker,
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
