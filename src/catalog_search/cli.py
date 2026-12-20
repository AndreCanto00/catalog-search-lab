"""Operator commands: build, validate, activate, roll back and serve."""

import argparse
import json
from pathlib import Path

import numpy as np
import psycopg

from catalog_search.artifacts import CatalogItem, build_artifact, load_artifact
from catalog_search.config import Settings
from catalog_search.data.abo import load_manifest
from catalog_search.engine import check_probes
from catalog_search.model import embedding_dir
from catalog_search.ranking import Weights, fuse
from catalog_search.registry import Registry, migrate
from catalog_search.vectors import exact_search

PROBES = 200


def build(settings: Settings, benchmark: Path, weights_file: Path, limit: int | None) -> str:
    """Build an artifact from the benchmark manifest and its embeddings."""
    products = load_manifest(benchmark)[:limit]
    folder = embedding_dir(settings.artifact_dir, benchmark)
    names = ("gallery_image", "query_image", "title")
    gallery, photo, title = (np.load(folder / f"{name}.npy")[:limit] for name in names)
    weights = Weights(**json.loads(weights_file.read_text())["weights"]["hybrid"])
    # Probes come from the train split only: queries that exact search answers in the top 10.
    train = np.array([row for row, p in enumerate(products) if p.split == "train"])
    queries = fuse(title[train], photo[train], weights.image)
    _, found = exact_search(gallery, queries, 10)
    usable = np.flatnonzero((found == train[:, None]).any(axis=1))[:PROBES]
    return build_artifact(
        settings.artifact_dir,
        [
            CatalogItem(
                product_id=p.product_id,
                title=p.title,
                product_type=p.product_type,
                description=p.description,
                image_path=p.gallery_image.path,
            )
            for p in products
        ],
        gallery,
        weights,
        json.loads((benchmark / "protocol.json").read_text())["manifest_sha256"],
        queries[usable],
        [products[row].product_id for row in train[usable]],
    )


def promote(settings: Settings, registry: Registry, version: str) -> None:
    """Validate a built artifact, then activate it. Invalid artifacts raise before any change."""
    artifact = load_artifact(settings.artifact_dir, version)
    recall = check_probes(artifact)
    registry.register(artifact)
    registry.activate(version)
    print(f"active {version} (known-query recall {recall:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_command = commands.add_parser("build", help="build an artifact and print its version")
    build_command.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    build_command.add_argument(
        "--weights", type=Path, default=Path("results/learned_validation.json")
    )
    build_command.add_argument("--limit", type=int, help="index only the first N products")
    commands.add_parser("migrate", help="create or update the database schema")
    commands.add_parser("promote", help="validate and activate").add_argument("version")
    commands.add_parser("rollback", help="activate the previous version")
    commands.add_parser("status", help="print the active version")
    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    options = parser.parse_args()
    settings = Settings()

    if options.command == "build":
        print(build(settings, options.benchmark, options.weights, options.limit))
        return
    if settings.database_url is None:
        parser.error("set CATALOG_DATABASE_URL")
    url = settings.database_url.get_secret_value()
    if options.command == "serve":
        import uvicorn

        from catalog_search.app import create_app

        uvicorn.run(create_app(settings), host=options.host, port=options.port, access_log=False)
    elif options.command == "migrate":
        with psycopg.connect(url) as connection:
            print("applied:", ", ".join(migrate(connection)) or "nothing")
    else:
        registry = Registry(url)
        try:
            if options.command == "promote":
                promote(settings, registry, options.version)
            elif options.command == "rollback":
                print(f"active {registry.rollback()}")
            else:
                print(registry.active_version() or "none")
        finally:
            registry.close()


if __name__ == "__main__":
    main()
