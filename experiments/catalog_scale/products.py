"""Choose the extra products that enlarge the catalog, and download their main photos.

usage: uv run python experiments/catalog_scale/products.py [--count-only]

The result depends only on the pinned ABO metadata, the rules below and the image bytes.
"""

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import httpx

from catalog_search.data.abo import (
    EXCLUDED_TYPES,
    WORDS,
    Groups,
    Listing,
    download_images,
    load_manifest,
    read_listings,
    stable_hash,
    write_atomic,
)
from catalog_search.data.schema import PhotoProduct
from catalog_search.images import InvalidImageError, decode_image

CATALOG = 100_000
SPARE = 1_500  # replace photos that fail the checks
CHUNK = 20_000  # download_images limits the bytes of one call

BENCHMARK = Path("benchmark")
ABO = Path("data/abo")
IMAGES = ABO / "images/small"
OUTPUT = Path("artifacts/catalog_scale/products.jsonl.gz")
REPORT = Path("experiments/catalog_scale/products.json")


def is_case(listing: Listing) -> bool:
    return listing["product_type"][0]["value"] in EXCLUDED_TYPES


def description(listing: Listing) -> str:
    """Bullet points in English as in the benchmark, or in any language when there are none."""
    points = listing.get("bullet_point") or []
    english = [p for p in points if p["language_tag"].startswith("en")]
    return " ".join(p["value"].strip() for p in english or points)[:1000]


def choose(rejected: Counter[str]) -> list[Listing]:
    """Everything except phone cases first, then phone cases, each in a fixed random order."""
    benchmark = load_manifest(BENCHMARK)
    with gzip.open(BENCHMARK / "v4/test.jsonl.gz", "rt", encoding="utf-8") as lines:
        unopened = {PhotoProduct.model_validate_json(line).product_id for line in lines}
    groups = Groups()
    listings: dict[str, Listing] = {}
    for listing in read_listings(ABO):
        product = f"product:{listing['item_id']}"
        for image in [listing.get("main_image_id"), *listing.get("other_image_id", [])]:
            if image:
                groups.join(product, f"image:{image}")
        for title in listing.get("item_name") or []:
            if words := " ".join(WORDS.findall(title["value"].casefold())):
                groups.join(product, f"title:{words}")
        if not listing.get("main_image_id"):
            rejected["missing_main_image"] += 1
            continue
        current = listings.get(listing["item_id"])
        if current is not None:
            rejected["duplicate_marketplace_listing"] += 1
        if current is None or listing["domain_name"] < current["domain_name"]:
            listings[listing["item_id"]] = listing
    ours = {product.product_id for product in benchmark}
    same = {groups.find(f"product:{item}") for item in ours}
    hidden = {groups.find(f"product:{item}") for item in unopened}
    chosen, photos = [], set()
    for item in sorted(listings, key=lambda i: (stable_hash("scale", i), i)):
        listing, group = listings[item], groups.find(f"product:{item}")
        if item in ours:
            continue
        if group in same:
            rejected["variant_of_benchmark_product"] += 1
        elif group in hidden:
            rejected["product_or_variant_of_unopened_v4_test"] += 1
        elif listing["main_image_id"] in photos:
            rejected["main_photo_already_chosen"] += 1
        else:
            photos.add(listing["main_image_id"])
            chosen.append(listing)
    return sorted(chosen, key=is_case)  # stable, so the random order stays inside each half


def main() -> None:
    rejected: Counter[str] = Counter()
    candidates = choose(rejected)
    print("candidates", Counter("case" if is_case(c) else "other" for c in candidates))
    print("rejected", dict(rejected))
    benchmark = load_manifest(BENCHMARK)
    needed = CATALOG - len(benchmark)
    with gzip.open(ABO / "images/metadata/images.csv.gz", "rt", encoding="utf-8") as rows:
        paths = {row["image_id"]: row["path"] for row in csv.DictReader(rows)}
    candidates = [c for c in candidates if c["main_image_id"] in paths][: needed + SPARE]
    wanted = [paths[c["main_image_id"]] for c in candidates]
    print("photos to download", sum(not (IMAGES / p).exists() for p in wanted), "of", len(wanted))
    if "--count-only" in sys.argv:
        return
    source = json.loads((BENCHMARK / "source.json").read_text())
    with httpx.Client(timeout=30, limits=httpx.Limits(max_connections=32)) as client:
        for start in range(0, len(wanted), CHUNK):
            download_images(client, source["base_url"], wanted[start : start + CHUNK], IMAGES)
            print("downloaded", min(start + CHUNK, len(wanted)), flush=True)

    seen = {ref.sha256 for p in benchmark for ref in (p.query_image, p.gallery_image)}
    kept = []
    for listing in candidates:
        if len(kept) == needed:
            break
        path = paths[listing["main_image_id"]]
        data = (IMAGES / path).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            rejected["photo_bytes_already_used"] += 1
            continue
        try:
            decode_image(data)
        except InvalidImageError:
            rejected["unreadable_image"] += 1
            continue
        seen.add(digest)
        kept.append(
            {
                "product_id": listing["item_id"],
                "product_type": listing["product_type"][0]["value"],
                "path": path,
                "sha256": digest,
                "description": description(listing),
            }
        )
    if len(kept) < needed:
        raise SystemExit(f"Only {len(kept)} of {needed} products")
    lines = "".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept).encode()
    write_atomic(OUTPUT, gzip.compress(lines, mtime=0))
    cases = sum(k["product_type"] in EXCLUDED_TYPES for k in kept)
    report = {
        "products_sha256": hashlib.sha256(lines).hexdigest(),
        "benchmark_products": len(benchmark),
        "added": len(kept),
        "added_without_phone_cases": len(kept) - cases,
        "added_phone_cases": cases,
        "without_description": sum(not k["description"] for k in kept),
        "photo_bytes": sum((IMAGES / str(k["path"])).stat().st_size for k in kept),
        "rejected": dict(sorted(rejected.items())),
        "largest_types": Counter(k["product_type"] for k in kept).most_common(10),
    }
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
