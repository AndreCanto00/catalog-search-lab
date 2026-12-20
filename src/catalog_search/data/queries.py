"""Fixed query sets, predeclared challenge slices and leakage checks (protocol v1)."""

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from catalog_search.data.abo import WORDS, stable_hash, write_atomic
from catalog_search.data.schema import Product, Query, QuerySet

PROTOCOL_VERSION = "1"
LOOKALIKE_JACCARD = 0.5
SPARSE_WORDS = 4
NEAR_IDENTICAL_BITS = 3
COLOR_AND_SHAPE_WORDS = frozenset(
    "beige black blue bronze brown charcoal cream gold gray green grey ivory navy orange pink "
    "purple red silver tan teal white yellow oval rectangle rectangular round square".split()
)


def words(text: str) -> set[str]:
    return set(WORDS.findall(text.casefold()))


def hash_distance(product: Product) -> int:
    return (int(product.query_image.dhash, 16) ^ int(product.gallery_image.dhash, 16)).bit_count()


def lookalikes(products: list[Product]) -> tuple[set[str], set[str]]:
    """Find products that are easy to confuse with another one of the same split and type.

    Returns products whose neighbor shares half of the title words, and the subset whose
    neighbor differs only in color or shape words.
    """
    buckets: defaultdict[tuple[str, str], list[tuple[str, set[str]]]] = defaultdict(list)
    for product in products:
        buckets[product.split, product.product_type].append(
            (product.product_id, words(product.title))
        )
    similar: set[str] = set()
    variants: set[str] = set()
    for bucket in buckets.values():
        for index, (left, a) in enumerate(bucket):
            for right, b in bucket[index + 1 :]:
                if a and b and len(a & b) >= LOOKALIKE_JACCARD * len(a | b):
                    similar |= {left, right}
                    if a ^ b <= COLOR_AND_SHAPE_WORDS:
                        variants |= {left, right}
    return similar, variants


def build_queries(products: list[Product]) -> list[Query]:
    similar, variants = lookalikes(products)
    queries = []
    for product in products:
        slices = []
        if product.product_id in similar:
            slices.append("lookalike")
        if product.product_id in variants:
            slices.append("color_or_shape_variant")
        if product.title.casefold() in product.description.casefold():
            slices.append("title_in_description")
        if len(WORDS.findall(product.title)) <= SPARSE_WORDS:
            slices.append("sparse_title")
        if hash_distance(product) <= NEAR_IDENTICAL_BITS:
            slices.append("near_identical_photo")

        def add(
            name: QuerySet,
            text: str | None,
            image: str | None,
            product: Product = product,
            slices: list[str] = slices,
        ) -> None:
            queries.append(
                Query(
                    query_id=f"{name}:{product.product_id}",
                    query_set=name,
                    split=product.split,
                    product_id=product.product_id,
                    text=text,
                    image_path=image,
                    slices=tuple(slices),
                )
            )

        photo = product.query_image.path
        add("text", product.title, None)
        add("image", None, photo)
        add("fusion", product.title, photo)
        if product.title_other:
            add("text_multilingual", product.title_other, None)
        # One product in ten also gets a fusion request with one input missing.
        bucket = stable_hash("incomplete", product.product_id) % 20
        if bucket == 0:
            add("fusion_incomplete", product.title, None)
        elif bucket == 1:
            add("fusion_incomplete", None, photo)
    return queries


def check_integrity(products: list[Product], queries: list[Query]) -> None:
    """Raise when the benchmark leaks data between splits or a query has no valid positive."""
    split_of = {product.product_id: product.split for product in products}
    if len(split_of) != len(products):
        raise ValueError("A product appears more than once")
    photos = Counter(
        ref.sha256 for product in products for ref in (product.query_image, product.gallery_image)
    )
    if shared := [digest for digest, count in photos.items() if count > 1]:
        raise ValueError(f"{len(shared)} photos are used more than once")
    if len({query.query_id for query in queries}) != len(queries):
        raise ValueError("A query ID appears more than once")
    gallery_paths = {product.gallery_image.path for product in products}
    for query in queries:
        if split_of.get(query.product_id) != query.split:
            raise ValueError(f"{query.query_id} has no positive in its own split")
        if query.text is None and query.image_path is None:
            raise ValueError(f"{query.query_id} is empty")
        if query.image_path in gallery_paths:
            raise ValueError(f"{query.query_id} uses a gallery photo")


def freeze_queries(
    benchmark: Path, products: list[Product], version: str = PROTOCOL_VERSION
) -> dict[str, Any]:
    queries = build_queries(products)
    check_integrity(products, queries)
    lines = "".join(query.model_dump_json() + "\n" for query in queries).encode()
    manifest = gzip.decompress((benchmark / "manifest.jsonl.gz").read_bytes())
    protocol = {
        "protocol_version": version,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "queries_sha256": hashlib.sha256(lines).hexdigest(),
        "queries": {
            split: dict(sorted(Counter(q.query_set for q in queries if q.split == split).items()))
            for split in ("train", "validation", "test")
        },
        "slices_per_split": {
            split: dict(
                sorted(
                    Counter(
                        name
                        for q in queries
                        if q.split == split and q.query_set == "text"
                        for name in q.slices
                    ).items()
                )
            )
            for split in ("train", "validation", "test")
        },
    }
    path = benchmark / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("Query sets differ from the frozen protocol.json")
    else:
        write_atomic(benchmark / "queries.jsonl.gz", gzip.compress(lines, mtime=0))
        write_atomic(path, (json.dumps(protocol, indent=1) + "\n").encode())
    return protocol


def load_queries(benchmark: Path) -> list[Query]:
    with gzip.open(benchmark / "queries.jsonl.gz", "rt", encoding="utf-8") as lines:
        return [Query.model_validate_json(line) for line in lines]
