"""Operator commands: build, compare, activate, roll back and serve."""

import argparse
import json
from itertools import batched
from pathlib import Path

import numpy as np
import psycopg

from catalog_search.artifacts import (
    CatalogItem,
    Evaluation,
    InvalidArtifactError,
    build_artifact,
    load_artifact,
)
from catalog_search.config import Settings
from catalog_search.data.abo import load_manifest, stable_hash
from catalog_search.engine import check_probes
from catalog_search.images import decode_image
from catalog_search.model import ExportedFiles, embedding_dir, read_adapter
from catalog_search.ranking import Weights, fuse
from catalog_search.registry import Registry, migrate
from catalog_search.release import check_quality, compare
from catalog_search.vectors import exact_search

PROBES = 200
EVALUATION_PRODUCTS = 1_000


def build(
    settings: Settings,
    benchmark: Path,
    weights_file: Path,
    limit: int | None = None,
    adapter_folder: Path | None = None,
    exported_folder: Path | None = None,
    reranker_file: Path | None = None,
) -> str:
    """Build an artifact from the benchmark manifest and the embeddings of one model."""
    products = load_manifest(benchmark)[:limit]
    adapter = read_adapter(adapter_folder) if adapter_folder else None
    folder = embedding_dir(settings.artifact_dir, benchmark, adapter)
    names = ("gallery_image", "query_image", "title", "title_other")
    gallery, photo, title, other = (np.load(folder / f"{name}.npy")[:limit] for name in names)
    chosen = json.loads(weights_file.read_text())["weights"]
    weights = Weights(**chosen.get("hybrid", chosen))
    # Probes come from the train split only: queries that exact search answers in the top 10.
    train = np.array([row for row, p in enumerate(products) if p.split == "train"])
    queries = fuse(title[train], photo[train], weights.image)
    _, found = exact_search(gallery, queries, 10)
    usable = np.flatnonzero((found == train[:, None]).any(axis=1))[:PROBES]
    # Validation products in an order that does not depend on the catalog, so releases share them.
    validation = [row for row, p in enumerate(products) if p.split == "validation"]
    validation.sort(key=lambda row: stable_hash("release", products[row].product_id))
    rows = validation[:EVALUATION_PRODUCTS]
    photos = [settings.data_dir / "abo/images/small" / products[r].query_image.path for r in rows]
    titles = [products[row].title for row in rows]
    titles_other = [products[row].title_other or "" for row in rows]
    vectors = {"title": title[rows], "title_other": other[rows], "photo": photo[rows]}
    exported = ExportedFiles.inside(exported_folder) if exported_folder else None
    if exported:
        # The gate must judge the model that will answer. The gallery keeps full precision.
        from catalog_search.exported import ExportedEncoder

        encoder = ExportedEncoder(exported)
        vectors = {
            "title": np.concatenate(
                [encoder.run_text(encoder.text_inputs(g)) for g in batched(titles, 16)]
            ),
            "title_other": np.concatenate(
                [encoder.run_text(encoder.text_inputs(g)) for g in batched(titles_other, 16)]
            ),
            "photo": np.concatenate(
                [
                    encoder.run_image(
                        encoder.image_inputs([decode_image(path.read_bytes()) for path in group])
                    )
                    for group in batched(photos, 16)
                ]
            ),
        }
    evaluation = Evaluation(
        product_ids=np.array([products[row].product_id for row in rows]),
        titles=np.array(titles),
        titles_other=np.array(titles_other),
        title_vectors=vectors["title"],
        title_other_vectors=vectors["title_other"],
        photo_vectors=vectors["photo"],
        first_photo=np.frombuffer(photos[0].read_bytes(), np.uint8),
    )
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
        evaluation,
        adapter,
        exported,
        reranker_file.read_bytes() if reranker_file else None,
    )


def promote(settings: Settings, registry: Registry, version: str) -> None:
    """Compare an artifact with the active version, then activate it. Failures change nothing."""
    artifact = load_artifact(settings.artifact_dir, version)
    recall = check_probes(artifact)
    if artifact.evaluation is None:
        raise InvalidArtifactError("The artifact has no evaluation queries")
    active = registry.active_version()
    if active is not None and active != version:
        try:
            current = load_artifact(settings.artifact_dir, active)
        except InvalidArtifactError as error:
            current = None  # a damaged active version must not block its replacement
            print(f"no quality comparison, the active version is unusable: {error}")
        if current is not None and current.evaluation is None:
            print("no quality comparison, the active version has no evaluation queries")
        elif current is not None:
            changes = compare(artifact, current)
            for name, change in changes.items():
                print(
                    f"{name}: MRR {change.active:.3f} -> {change.candidate:.3f} "
                    f"({change.queries} queries)"
                )
            check_quality(changes)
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
    build_command.add_argument("--adapter", type=Path, help="folder of a LoRA adapter")
    build_command.add_argument(
        "--exported", type=Path, help="folder with photo.onnx and title.onnx, made from the adapter"
    )
    build_command.add_argument(
        "--reranker",
        type=Path,
        help="reranker.safetensors, trained with the vectors of the adapter",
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
        if options.exported and not options.adapter:
            parser.error("--exported needs the --adapter that it was made from")
        if options.reranker and not options.adapter:
            parser.error("--reranker needs the --adapter that it was trained with")
        print(
            build(
                settings,
                options.benchmark,
                options.weights,
                options.limit,
                options.adapter,
                options.exported,
                options.reranker,
            )
        )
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
