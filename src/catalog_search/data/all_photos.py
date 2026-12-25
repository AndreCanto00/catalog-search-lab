"""Protocol v4: every photo of the training products, and a third untouched test split.

v1 and v2 used all but two of the listings that pass their rules. v4 therefore takes listings with
a title in any language and needs no description. Its scores cannot be compared with those of v1 or
v2. Embed the v4 test split only after a model and its settings are locked. The plan is in
docs/SHORTCUT_PLAN.md.
"""

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any

import httpx

from catalog_search.data.abo import (
    EXCLUDED_TYPES,
    WORDS,
    Groups,
    Listing,
    difference_hash,
    download_images,
    download_metadata,
    load_manifest,
    localized,
    read_listings,
    second_image,
    stable_hash,
    write_atomic,
)
from catalog_search.data.gallery import check_gallery, load_gallery, other_photos, select_photos
from catalog_search.data.schema import GalleryPhotos, ImageRef, PhotoProduct, Product

TEST_PRODUCTS = 5_000
SPARE_CANDIDATES = 500  # replace candidates that fail image checks


def title_key(title: str) -> str:
    return " ".join(WORDS.findall(title.casefold()))


def unused_listings(
    listings: Iterable[Listing],
    used_ids: Collection[str],
    paths: Collection[str],
    rejected: Counter[str],
) -> list[Listing]:
    """One listing per variant group that has no link to a used product, in a fixed order.

    A link is a shared product ID, photo or title in any language. It also counts through listings
    that are not eligible themselves.
    """
    groups, known = Groups(), set(paths)
    eligible: dict[str, Listing] = {}
    for listing in listings:
        product = f"product:{listing['item_id']}"
        for image in [listing.get("main_image_id"), *listing.get("other_image_id", [])]:
            if image:
                groups.join(product, f"image:{image}")
        titles = [t["value"] for t in listing.get("item_name") or [] if title_key(t["value"])]
        for title in titles:
            groups.join(product, f"title:{title_key(title)}")
        if listing["product_type"][0]["value"] in EXCLUDED_TYPES:
            rejected["excluded_product_type"] += 1
        elif not titles:
            rejected["missing_title"] += 1
        elif not {listing.get("main_image_id"), second_image(listing)} <= known:
            rejected["missing_main_or_second_image"] += 1
        else:
            current = eligible.get(listing["item_id"])
            if current is None or listing["domain_name"] < current["domain_name"]:
                eligible[listing["item_id"]] = listing
    used = {groups.find(f"product:{item_id}") for item_id in used_ids}
    members: defaultdict[str, list[str]] = defaultdict(list)
    for item_id in eligible:
        group = groups.find(f"product:{item_id}")
        if group in used:
            rejected["linked_to_a_v1_or_v2_product"] += 1
        else:
            members[group].append(item_id)
    chosen = [min(ids, key=lambda i: stable_hash("variant", i)) for ids in members.values()]
    rejected["variant_of_selected_product"] += sum(map(len, members.values())) - len(chosen)
    chosen.sort(key=lambda i: (stable_hash("select", i), i))
    return [eligible[i] for i in chosen]


def image_ref(images: Path, image_id: str, path: str) -> ImageRef:
    data = (images / path).read_bytes()
    return ImageRef(
        image_id=image_id,
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        dhash=difference_hash(data),
    )


def readable(
    images: Path, paths: dict[str, str], ids: Iterable[str], rejected: Counter[str]
) -> list[ImageRef]:
    found = []
    for image in ids:
        try:
            found.append(image_ref(images, image, paths[image]))
        except (OSError, ValueError):
            rejected["unreadable_image"] += 1
    return found


def to_photo_product(listing: Listing, query: ImageRef, gallery: ImageRef) -> PhotoProduct:
    """The English title when there is one, otherwise the first by language tag."""
    names = localized(listing["item_name"], english=True) or sorted(
        localized(listing["item_name"], english=False), key=lambda name: name["language_tag"]
    )
    return PhotoProduct(
        product_id=listing["item_id"],
        domain=listing["domain_name"],
        product_type=listing["product_type"][0]["value"],
        title=names[0]["value"],
        title_language=names[0]["language_tag"],
        query_image=query,
        gallery_image=gallery,
    )


def select_test(
    candidates: list[Listing],
    paths: dict[str, str],
    images: Path,
    used_photos: set[str],
    rejected: Counter[str],
    size: int = TEST_PRODUCTS,
) -> list[PhotoProduct]:
    """The first valid products, with every photo that no other product uses."""
    products: list[PhotoProduct] = []
    seen = set(used_photos)
    for listing in candidates:
        if len(products) == size:
            break
        pair = [str(second_image(listing)), listing["main_image_id"]]
        refs = readable(images, paths, pair, rejected)
        hashes = {ref.sha256 for ref in refs}
        if len(hashes) < 2 or hashes & seen:
            rejected["unreadable_or_repeated_product_photo"] += 1
            continue
        seen |= hashes
        products.append(to_photo_product(listing, *refs))
    if len(products) < size:
        raise ValueError(f"Only {len(products)} products for a test split of {size}")
    products.sort(key=lambda product: product.product_id)
    ids = other_photos(candidates, products)
    others = {
        p.product_id: [
            ref
            for ref in readable(
                images, paths, (i for i in ids[p.product_id] if i in paths), rejected
            )
            if ref.sha256 not in used_photos
        ]
        for p in products
    }
    gallery = select_photos(products, others, rejected)
    check_gallery(products, gallery)
    return [
        p.model_copy(update={"other_photos": entry.photos[1:]})
        for p, entry in zip(products, gallery, strict=True)
    ]


def held_out_photos(benchmark: Path, v4: Sequence[PhotoProduct] = ()) -> set[str]:
    """SHA-256 of every photo that an evaluation of v1, v2, v3 or v4 uses."""
    v1 = load_manifest(benchmark)
    held_out = [p for p in v1 + load_manifest(benchmark / "v2") if p.split != "train"]
    ids = {p.product_id for p in held_out}
    pairs: list[Product | PhotoProduct] = [*held_out, *v4]
    refs = [ref for p in pairs for ref in (p.query_image, p.gallery_image)]
    refs += [ref for g in load_gallery(benchmark) if g.product_id in ids for ref in g.photos]
    refs += [ref for p in v4 for ref in p.other_photos]
    return {ref.sha256 for ref in refs}


def freeze(path: Path, records: Sequence[GalleryPhotos | PhotoProduct]) -> str:
    """Write the records once; later runs must produce the same bytes. Returns their SHA-256."""
    lines = "".join(record.model_dump_json() + "\n" for record in records).encode()
    if path.exists():
        if gzip.decompress(path.read_bytes()) != lines:
            raise ValueError(f"The result differs from the committed {path.name}")
    else:
        write_atomic(path, gzip.compress(lines, mtime=0))
    return hashlib.sha256(lines).hexdigest()


def photo_counts(numbers: Iterable[int]) -> dict[str, int]:
    return {str(n): count for n, count in sorted(Counter(numbers).items())}


def prepare(benchmark: Path, data_dir: Path) -> dict[str, Any]:
    """Create or verify benchmark/v4 and download the photos it names."""
    source = json.loads((benchmark / "source.json").read_text())
    root, target = data_dir / "abo", benchmark / "v4"
    images = root / "images/small"
    used: list[Product] = load_manifest(benchmark) + load_manifest(benchmark / "v2")
    train = [p for p in used if p.split == "train"]
    skipped: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    training_rejected: Counter[str] = Counter()
    with httpx.Client(timeout=30, limits=httpx.Limits(max_connections=32)) as client:
        download_metadata(client, source, root)
        with gzip.open(root / "images/metadata/images.csv.gz", "rt", encoding="utf-8") as rows:
            paths = {row["image_id"]: row["path"] for row in csv.DictReader(rows)}
        listings = list(read_listings(root))
        ids = other_photos(listings, train)
        ids = {item: [i for i in found if i in paths] for item, found in ids.items()}
        unused = unused_listings(listings, {p.product_id for p in used}, paths, skipped)
        candidates = unused[: TEST_PRODUCTS + SPARE_CANDIDATES]
        for group in (
            [i for found in ids.values() for i in found],
            [i for c in candidates for i in (c["main_image_id"], *c["other_image_id"])],
        ):
            wanted = sorted({paths[i] for i in group if i in paths})
            download_images(client, source["base_url"], wanted, images)

    held_out = held_out_photos(benchmark)
    extra = {}
    for p in train:
        found = readable(images, paths, ids[p.product_id], training_rejected)
        extra[p.product_id] = [ref for ref in found if ref.sha256 not in held_out]
        training_rejected["used_by_a_held_out_product"] += len(found) - len(extra[p.product_id])
    training = select_photos(train, extra, training_rejected)
    check_gallery(train, training)

    used_photos = held_out | {ref.sha256 for g in training for ref in g.photos}
    used_photos |= {p.query_image.sha256 for p in train}
    test = select_test(candidates, paths, images, used_photos, rejected)

    protocol = {
        "protocol_version": "4",
        "training": {
            "sha256": freeze(target / "training_photos.jsonl.gz", training),
            "products": len(training),
            "photos_beyond_query_and_main": sum(len(g.photos) - 1 for g in training),
            "products_by_photos_beyond_query_and_main": photo_counts(
                len(g.photos) - 1 for g in training
            ),
            "rejected_photos": dict(sorted(training_rejected.items())),
        },
        "test": {
            "sha256": freeze(target / "test.jsonl.gz", test),
            "products": len(test),
            "gallery_photos": sum(1 + len(p.other_photos) for p in test),
            "products_by_gallery_photos": photo_counts(1 + len(p.other_photos) for p in test),
            "title_languages": dict(Counter(p.title_language for p in test).most_common()),
            "product_types": len({p.product_type for p in test}),
            "rejected": dict(sorted(rejected.items())),
        },
        "unused_product_groups": len(unused),
        "listings_skipped": dict(sorted(skipped.items())),
    }
    path = target / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("The result differs from the frozen protocol.json")
    else:
        write_atomic(path, (json.dumps(protocol, indent=1) + "\n").encode())
    return protocol


def load_training_photos(benchmark: Path) -> list[GalleryPhotos]:
    with gzip.open(benchmark / "v4/training_photos.jsonl.gz", "rt", encoding="utf-8") as lines:
        return [GalleryPhotos.model_validate_json(line) for line in lines]


def load_v4(benchmark: Path) -> list[PhotoProduct]:
    with gzip.open(benchmark / "v4/test.jsonl.gz", "rt", encoding="utf-8") as lines:
        return [PhotoProduct.model_validate_json(line) for line in lines]


if __name__ == "__main__":
    from catalog_search.config import Settings

    print(json.dumps(prepare(Path("benchmark"), Settings().data_dir), indent=1))
