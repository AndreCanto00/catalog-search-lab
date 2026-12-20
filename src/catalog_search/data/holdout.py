"""Protocol v2: an untouched test split and more training products, from listings v1 never used.

The v1 test split has been used to report results, so a new model choice needs new test products.
Selection continues the fixed v1 order and applies the same rules. No photo, product or variant
group is shared with v1. Embed the test split only after a model and its settings are locked.
"""

import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from catalog_search.data.abo import (
    difference_hash,
    download_images,
    download_metadata,
    load_manifest,
    read_listings,
    second_image,
    select_candidates,
    to_product,
    write_atomic,
)
from catalog_search.data.queries import freeze_queries
from catalog_search.data.schema import ImageRef, Product

TEST_PRODUCTS = 5_000


def select_products(
    candidates: list[dict[str, Any]],
    paths: dict[str, str],
    images: Path,
    used: list[Product],
    rejected: Counter[str],
    test_products: int = TEST_PRODUCTS,
) -> list[Product]:
    """The first valid unused products become the test split, the others the training split."""
    used_ids = {product.product_id for product in used}
    seen = {ref.sha256 for p in used for ref in (p.query_image, p.gallery_image)}
    products: list[Product] = []
    for listing in candidates:
        if listing["item_id"] in used_ids:
            continue
        refs = []
        try:
            for image_id in (second_image(listing), listing["main_image_id"]):
                path = paths[str(image_id)]
                data = (images / path).read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                refs.append(
                    ImageRef(
                        image_id=str(image_id),
                        path=path,
                        sha256=digest,
                        dhash=difference_hash(data),
                    )
                )
            product = to_product(listing, refs[0], refs[1])
        except (OSError, ValueError, KeyError):
            rejected["invalid_record_or_image"] += 1
            continue
        hashes = {ref.sha256 for ref in refs}
        if len(hashes) < 2 or hashes & seen:
            rejected["duplicate_image_bytes"] += 1
            continue
        seen |= hashes
        split = "test" if len(products) < test_products else "train"
        products.append(product.model_copy(update={"split": split}))
    if len(products) < test_products:
        raise ValueError(f"Only {len(products)} products for a test split of {test_products}")
    return sorted(products, key=lambda product: product.product_id)


def prepare(benchmark: Path, data_dir: Path) -> dict[str, Any]:
    """Create or verify benchmark/v2 and download the images it names."""
    source = json.loads((benchmark / "source.json").read_text())
    root, target = data_dir / "abo", benchmark / "v2"
    images = root / "images/small"
    used = load_manifest(benchmark)
    used_ids = {product.product_id for product in used}
    rejected: Counter[str] = Counter()
    with httpx.Client(timeout=30, limits=httpx.Limits(max_connections=32)) as client:
        download_metadata(client, source, root)
        with gzip.open(root / "images/metadata/images.csv.gz", "rt", encoding="utf-8") as rows:
            paths = {row["image_id"]: row["path"] for row in csv.DictReader(rows)}
        candidates = [
            c
            for c in select_candidates(read_listings(root), rejected)
            if c["item_id"] not in used_ids
        ]
        wanted = [
            paths[i]
            for c in candidates
            for i in (second_image(c), c["main_image_id"])
            if i in paths
        ]
        download_images(client, source["base_url"], sorted(set(wanted)), images)
    skipped: Counter[str] = Counter()
    products = select_products(candidates, paths, images, used, skipped)
    lines = "".join(product.model_dump_json() + "\n" for product in products).encode()
    digest = hashlib.sha256(lines).hexdigest()
    manifest = target / "manifest.jsonl.gz"
    if manifest.exists():
        committed = hashlib.sha256(gzip.decompress(manifest.read_bytes())).hexdigest()
        if committed != digest:
            raise ValueError(f"Manifest {digest} differs from committed manifest {committed}")
    else:
        write_atomic(manifest, gzip.compress(lines, mtime=0))
    protocol = freeze_queries(target, products, version="2")
    return {"candidates": len(candidates), "skipped": dict(skipped), **protocol}


if __name__ == "__main__":
    from catalog_search.config import Settings

    print(json.dumps(prepare(Path("benchmark"), Settings().data_dir), indent=1))
