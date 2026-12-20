"""Deterministic, resumable download of a bounded Amazon Berkeley Objects subset.

The result depends only on the pinned metadata files, the constants below and the image bytes.
Every file is written to a temporary name and renamed, so an interrupted run resumes cleanly.
"""

import csv
import gzip
import hashlib
import io
import json
import os
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from pydantic import ValidationError

from catalog_search.data.schema import ImageRef, Product, Split

SEED = "catalog-search-lab-v1"
PRODUCTS = 10_000
SPARE_CANDIDATES = 500  # replace candidates that fail image checks
MAX_IMAGE_BYTES = 2_000_000
MAX_TOTAL_IMAGE_BYTES = 600_000_000
DESCRIPTION_CHARS = 1_000
EXCLUDED_TYPES = {"CELLULAR_PHONE_CASE"}  # 44% of listings: one product shape, many prints
WORDS = re.compile(r"\w+")

Listing = dict[str, Any]


def stable_hash(*parts: str) -> int:
    return int.from_bytes(hashlib.sha256("\0".join((SEED, *parts)).encode()).digest()[:8], "big")


def split_for(product_id: str) -> Split:
    bucket = stable_hash("split", product_id) % 10
    return "train" if bucket < 2 else "validation" if bucket < 5 else "test"


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.part")
    temporary.write_bytes(data)
    temporary.replace(path)


def fetch(client: httpx.Client, url: str, limit: int) -> bytes:
    """Download at most `limit` bytes; check the body against S3's MD5 ETag when it is one."""
    for attempt in range(5):
        try:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                body = bytearray()
                for chunk in response.iter_bytes():
                    body += chunk
                    if len(body) > limit:
                        raise ValueError(f"{url} exceeds {limit} bytes")
                etag = response.headers.get("etag", "").strip('"')
            if re.fullmatch(r"[0-9a-f]{32}", etag):
                if hashlib.md5(body, usedforsecurity=False).hexdigest() != etag:
                    raise httpx.TransportError(f"MD5 mismatch for {url}")
            return bytes(body)
        except httpx.HTTPStatusError as error:
            if error.response.status_code < 500 or attempt == 4:
                raise
        except httpx.TransportError:
            if attempt == 4:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download_metadata(client: httpx.Client, source: dict[str, Any], root: Path) -> None:
    for name, pin in source["files"].items():
        path = root / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == pin["sha256"]:
            continue
        data = fetch(client, f"{source['base_url']}/{name}", pin["bytes"])
        if hashlib.sha256(data).hexdigest() != pin["sha256"]:
            raise ValueError(f"{name} changed upstream: SHA-256 differs from source.json")
        write_atomic(path, data)


def read_listings(root: Path) -> Iterator[Listing]:
    for path in sorted((root / "listings/metadata").glob("listings_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                yield json.loads(line)


def localized(values: list[dict[str, str]] | None, english: bool) -> list[dict[str, str]]:
    return [
        value
        for value in values or []
        if value["language_tag"].startswith("en") == english and value["value"].strip()
    ]


def rejection(listing: Listing) -> str | None:
    if listing["product_type"][0]["value"] in EXCLUDED_TYPES:
        return "excluded_product_type"
    if not localized(listing.get("item_name"), english=True):
        return "missing_english_title"
    if not listing.get("main_image_id"):
        return "missing_main_image"
    if not second_image(listing):
        return "missing_second_image"
    if not localized(listing.get("bullet_point"), english=True):
        return "missing_english_description"
    return None


def second_image(listing: Listing) -> str | None:
    main = listing.get("main_image_id")
    return next((i for i in listing.get("other_image_id", []) if i != main), None)


class Groups:
    """Union-find over listings that share a product ID, an image or an English title."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, left: str, right: str) -> None:
        self.parent[self.find(left)] = self.find(right)


def select_candidates(listings: Iterable[Listing], rejected: Counter[str]) -> list[Listing]:
    """Return one listing per variant group, in a fixed pseudo-random order.

    Size and color variants often share photos. Keeping two of them would make a correct answer
    count as wrong, and could place the same photo in two splits.
    """
    groups = Groups()
    eligible: dict[str, Listing] = {}
    for listing in listings:
        product = f"product:{listing['item_id']}"
        for image in [listing.get("main_image_id"), *listing.get("other_image_id", [])]:
            if image:
                groups.join(product, f"image:{image}")
        for title in localized(listing.get("item_name"), english=True):
            words = " ".join(WORDS.findall(title["value"].casefold()))
            groups.join(product, f"title:{words}")
        if reason := rejection(listing):
            rejected[reason] += 1
            continue
        current = eligible.get(listing["item_id"])
        if current is not None:
            rejected["duplicate_marketplace_listing"] += 1
        if current is None or listing["domain_name"] < current["domain_name"]:
            eligible[listing["item_id"]] = listing
    members: defaultdict[str, list[str]] = defaultdict(list)
    for item_id in eligible:
        members[groups.find(f"product:{item_id}")].append(item_id)
    chosen = [min(ids, key=lambda i: stable_hash("variant", i)) for ids in members.values()]
    rejected["variant_of_selected_product"] += len(eligible) - len(chosen)
    chosen.sort(key=lambda i: (stable_hash("select", i), i))
    return [eligible[i] for i in chosen]


def difference_hash(data: bytes) -> str:
    """64-bit perceptual hash, used to report near-identical query and gallery photos."""
    with Image.open(io.BytesIO(data)) as image:
        pixels = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR).tobytes()
    bits = 0
    for row in range(8):
        for column in range(8):
            offset = row * 9 + column
            bits = bits << 1 | (pixels[offset] > pixels[offset + 1])
    return f"{bits:016x}"


def to_product(listing: Listing, query: ImageRef, gallery: ImageRef) -> Product:
    other = min(
        localized(listing["item_name"], english=False),
        key=lambda value: value["language_tag"],
        default=None,
    )
    description = " ".join(
        value["value"].strip() for value in localized(listing["bullet_point"], english=True)
    )
    return Product(
        product_id=listing["item_id"],
        domain=listing["domain_name"],
        product_type=listing["product_type"][0]["value"],
        split=split_for(listing["item_id"]),
        title=localized(listing["item_name"], english=True)[0]["value"],
        title_other=other["value"] if other else None,
        title_other_language=other["language_tag"] if other else None,
        description=description[:DESCRIPTION_CHARS],
        query_image=query,
        gallery_image=gallery,
    )


def download_images(client: httpx.Client, base_url: str, paths: list[str], root: Path) -> None:
    missing = [path for path in paths if not (root / path).exists()]
    total = sum((root / path).stat().st_size for path in paths if (root / path).exists())

    def get(path: str) -> int:
        data = fetch(client, f"{base_url}/images/small/{path}", MAX_IMAGE_BYTES)
        write_atomic(root / path, data)
        return len(data)

    with ThreadPoolExecutor(max_workers=32) as pool:
        for start in range(0, len(missing), 512):
            total += sum(pool.map(get, missing[start : start + 512]))
            if total > MAX_TOTAL_IMAGE_BYTES:
                raise ValueError(f"Image download exceeds {MAX_TOTAL_IMAGE_BYTES} bytes")


def build_manifest(
    candidates: list[Listing], paths: dict[str, str], images: Path, rejected: Counter[str]
) -> list[Product]:
    """Validate candidates in order and keep the first PRODUCTS whose photos are all distinct."""
    products: list[Product] = []
    seen: set[str] = set()
    for listing in candidates:
        if len(products) == PRODUCTS:
            break
        refs = []
        try:
            for image_id in (second_image(listing), listing["main_image_id"]):
                assert image_id is not None  # noqa: S101 - guaranteed by rejection()
                data = (images / paths[image_id]).read_bytes()
                refs.append(
                    ImageRef(
                        image_id=image_id,
                        path=paths[image_id],
                        sha256=hashlib.sha256(data).hexdigest(),
                        dhash=difference_hash(data),
                    )
                )
            product = to_product(listing, refs[0], refs[1])
        except ValidationError:
            rejected["invalid_schema"] += 1
            continue
        except OSError:
            rejected["unreadable_image"] += 1
            continue
        hashes = {ref.sha256 for ref in refs}
        if len(hashes) < 2 or hashes & seen:
            rejected["duplicate_image_bytes"] += 1
            continue
        seen |= hashes
        products.append(product)
    if len(products) < PRODUCTS:
        raise ValueError(f"Only {len(products)} of {PRODUCTS} products passed validation")
    return sorted(products, key=lambda product: product.product_id)


def prepare(benchmark: Path, data_dir: Path) -> dict[str, Any]:
    """Create or verify benchmark/manifest.jsonl.gz and download the images it names."""
    source = json.loads((benchmark / "source.json").read_text())
    root = data_dir / "abo"
    images = root / "images/small"
    rejected: Counter[str] = Counter()
    limits = httpx.Limits(max_connections=32)
    with httpx.Client(timeout=30, limits=limits) as client:
        download_metadata(client, source, root)
        with gzip.open(root / "images/metadata/images.csv.gz", "rt", encoding="utf-8") as rows:
            paths = {row["image_id"]: row["path"] for row in csv.DictReader(rows)}
        candidates = select_candidates(read_listings(root), rejected)
        candidates = candidates[: PRODUCTS + SPARE_CANDIDATES]
        wanted = [
            paths[image]
            for listing in candidates
            for image in (second_image(listing), listing["main_image_id"])
            if image in paths
        ]
        download_images(client, source["base_url"], wanted, images)
    candidates = [c for c in candidates if {c["main_image_id"], second_image(c)} <= paths.keys()]
    products = build_manifest(candidates, paths, images, rejected)
    lines = "".join(product.model_dump_json() + "\n" for product in products).encode()
    digest = hashlib.sha256(lines).hexdigest()
    report = {
        "seed": SEED,
        "manifest_sha256": digest,
        "products": len(products),
        "splits": dict(sorted(Counter(product.split for product in products).items())),
        "rejected": dict(sorted(rejected.items())),
    }
    manifest = benchmark / "manifest.jsonl.gz"
    if manifest.exists():
        committed = hashlib.sha256(gzip.decompress(manifest.read_bytes())).hexdigest()
        if committed != digest:
            raise ValueError(f"Manifest {digest} differs from committed manifest {committed}")
    else:
        write_atomic(manifest, gzip.compress(lines, mtime=0))
        write_atomic(benchmark / "data_report.json", (json.dumps(report, indent=1) + "\n").encode())
    return report


def load_manifest(benchmark: Path) -> list[Product]:
    with gzip.open(benchmark / "manifest.jsonl.gz", "rt", encoding="utf-8") as lines:
        return [Product.model_validate_json(line) for line in lines]


if __name__ == "__main__":
    from catalog_search.config import Settings

    print(json.dumps(prepare(Path("benchmark"), Settings().data_dir), indent=1))
