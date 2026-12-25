"""Protocol v3: the products and queries of v1, with several catalog photos for each product.

The query photo never enters the gallery. Neither does a photo that looks almost the same, or one
that also belongs to another product of the catalog.
"""

import csv
import gzip
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import httpx

from catalog_search.data.abo import (
    Listing,
    difference_hash,
    download_images,
    load_manifest,
    read_listings,
    second_image,
    write_atomic,
)
from catalog_search.data.queries import NEAR_IDENTICAL_BITS
from catalog_search.data.schema import GalleryPhotos, ImageRef, PhotoProduct, Product


def other_photos(
    listings: Iterable[Listing], products: Sequence[Product | PhotoProduct]
) -> dict[str, list[str]]:
    """IDs of the photos that each product's own listing has beyond its two v1 photos, in order."""
    wanted = {p.product_id: p for p in products}
    found: dict[str, list[str]] = {}
    for listing in listings:
        product = wanted.get(listing["item_id"])
        if (
            product is None
            or product.product_id in found
            or listing["domain_name"] != product.domain
        ):
            continue
        used = (product.gallery_image.image_id, product.query_image.image_id)
        if (listing.get("main_image_id"), second_image(listing)) != used:
            continue
        others = dict.fromkeys(listing.get("other_image_id", []))
        found[product.product_id] = [image for image in others if image not in used]
    return found


def select_photos(
    products: Sequence[Product | PhotoProduct],
    candidates: dict[str, list[ImageRef]],
    rejected: Counter[str],
) -> list[GalleryPhotos]:
    """The main photo, then the others that cannot leak the query or belong to two products."""
    owners = Counter(
        digest
        for p in products
        for digest in {
            p.query_image.sha256,
            p.gallery_image.sha256,
            *(ref.sha256 for ref in candidates[p.product_id]),
        }
    )
    out = []
    for product in products:
        query = product.query_image
        photos, seen = [product.gallery_image], {product.gallery_image.sha256, query.sha256}
        for ref in candidates[product.product_id]:
            distance = (int(ref.dhash, 16) ^ int(query.dhash, 16)).bit_count()
            if ref.sha256 in seen:
                rejected["repeated_in_product"] += 1
            elif owners[ref.sha256] > 1:
                rejected["used_by_another_product"] += 1
            elif distance <= NEAR_IDENTICAL_BITS:
                rejected["looks_like_the_query_photo"] += 1
            else:
                photos.append(ref)
            seen.add(ref.sha256)
        out.append(GalleryPhotos(product_id=product.product_id, photos=tuple(photos)))
    return out


def check_gallery(products: Sequence[Product | PhotoProduct], gallery: list[GalleryPhotos]) -> None:
    """Raise when a query photo is in the gallery or a photo belongs to two products."""
    if [g.product_id for g in gallery] != [p.product_id for p in products]:
        raise ValueError("The gallery and the manifest list different products")
    owners = Counter(ref.sha256 for g in gallery for ref in g.photos)
    if owners.most_common(1)[0][1] > 1:
        raise ValueError("A gallery photo is used more than once")
    if any(p.query_image.sha256 in owners for p in products):
        raise ValueError("A query photo is in the gallery")
    for product, entry in zip(products, gallery, strict=True):
        if entry.photos[0] != product.gallery_image:
            raise ValueError("The first photo must be the main photo of v1")
        for ref in entry.photos[1:]:
            distance = int(ref.dhash, 16) ^ int(product.query_image.dhash, 16)
            if distance.bit_count() <= NEAR_IDENTICAL_BITS:
                raise ValueError(f"{product.product_id} has a copy of its query photo")


def prepare(benchmark: Path, data_dir: Path) -> dict[str, Any]:
    """Create or verify benchmark/v3 and download the photos it names."""
    source = json.loads((benchmark / "source.json").read_text())
    root, target = data_dir / "abo", benchmark / "v3"
    images = root / "images/small"
    products = load_manifest(benchmark)
    with gzip.open(root / "images/metadata/images.csv.gz", "rt", encoding="utf-8") as rows:
        paths = {row["image_id"]: row["path"] for row in csv.DictReader(rows)}
    others = other_photos(read_listings(root), products)
    others = {p.product_id: [i for i in others[p.product_id] if i in paths] for p in products}
    wanted = sorted({paths[image] for ids in others.values() for image in ids})
    with httpx.Client(timeout=30, limits=httpx.Limits(max_connections=32)) as client:
        download_images(client, source["base_url"], wanted, images)

    rejected: Counter[str] = Counter()
    candidates: dict[str, list[ImageRef]] = {}
    for product_id, ids in others.items():
        candidates[product_id] = []
        for image in ids:
            data = (images / paths[image]).read_bytes()
            try:
                dhash = difference_hash(data)
            except OSError:
                rejected["unreadable_image"] += 1
                continue
            digest = hashlib.sha256(data).hexdigest()
            candidates[product_id].append(
                ImageRef(image_id=image, path=paths[image], sha256=digest, dhash=dhash)
            )
    gallery = select_photos(products, candidates, rejected)
    check_gallery(products, gallery)

    lines = "".join(entry.model_dump_json() + "\n" for entry in gallery).encode()
    v1 = json.loads((benchmark / "protocol.json").read_text())
    protocol = {
        "protocol_version": "3",
        "products_and_queries": {k: v1[k] for k in ("manifest_sha256", "queries_sha256")},
        "gallery_sha256": hashlib.sha256(lines).hexdigest(),
        "photos": sum(len(entry.photos) for entry in gallery),
        "products_by_photo_count": {
            str(n): c for n, c in sorted(Counter(len(entry.photos) for entry in gallery).items())
        },
        "rejected": dict(sorted(rejected.items())),
    }
    path = target / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("The gallery differs from the frozen protocol.json")
    else:
        write_atomic(target / "gallery.jsonl.gz", gzip.compress(lines, mtime=0))
        write_atomic(path, (json.dumps(protocol, indent=1) + "\n").encode())
    return protocol


def load_gallery(benchmark: Path) -> list[GalleryPhotos]:
    with gzip.open(benchmark / "v3/gallery.jsonl.gz", "rt", encoding="utf-8") as lines:
        return [GalleryPhotos.model_validate_json(line) for line in lines]


if __name__ == "__main__":
    from catalog_search.config import Settings

    print(json.dumps(prepare(Path("benchmark"), Settings().data_dir), indent=1))
