"""Immutable snapshots and transparent retrieval baselines."""

from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

TOKEN = re.compile(r"[\w]+", re.UNICODE)


def tokenize(value: str) -> list[str]:
    return TOKEN.findall(value.casefold())


def image_features(raw: bytes) -> list[float]:
    """Coarse RGB histogram: intentionally a baseline, not a learned embedding."""
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            image.thumbnail((128, 128))
            bins = [0] * 24
            pixels = list(image.getdata())
            for pixel in pixels:
                for channel, value in enumerate(pixel):
                    bins[channel * 8 + value // 32] += 1
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Invalid image") from exc
    if not pixels:
        raise ValueError("Empty image")
    scale = math.sqrt(sum(x * x for x in bins))
    return [x / scale for x in bins]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def build_snapshot(catalog_path: Path, store: Path) -> str:
    """Build offline, then atomically switch CURRENT to the complete snapshot."""
    records = json.loads(catalog_path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError("Catalog must be a nonempty JSON list")
    seen: set[str] = set()
    docs = []
    for row in records:
        product_id = row["id"]
        if not isinstance(product_id, str) or not product_id or product_id in seen:
            raise ValueError("Product IDs must be unique nonempty strings")
        seen.add(product_id)
        title = row["title"]
        if not isinstance(title, str) or not title:
            raise ValueError("Product titles must be nonempty strings")
        image_path = row.get("image")
        visual = None
        if image_path:
            path = (catalog_path.parent / image_path).resolve()
            if not path.is_relative_to(catalog_path.parent.resolve()):
                raise ValueError("Image must be inside catalog directory")
            visual = image_features(path.read_bytes())
        docs.append(
            {
                "id": product_id,
                "title": title,
                "tokens": dict(Counter(tokenize(title))),
                "visual": visual,
            }
        )
    docs.sort(key=lambda d: d["id"])
    payload = {"schema": 1, "docs": docs}
    import hashlib

    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    version = hashlib.sha256(data).hexdigest()[:16]
    store.mkdir(parents=True, exist_ok=True)
    target = store / f"{version}.json"
    if not target.exists():
        _atomic_write(target, data)
    _atomic_write(store / "CURRENT", version.encode())
    return version


def _atomic_write(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


class SearchIndex:
    def __init__(self, store: Path):
        self.store = store
        self.version = ""
        self.docs: list[dict] = []
        self.idf: dict[str, float] = {}
        self.reload()

    def reload(self) -> None:
        version = (self.store / "CURRENT").read_text().strip()
        if version == self.version:
            return
        payload = json.loads((self.store / f"{version}.json").read_text())
        if payload["schema"] != 1:
            raise ValueError("Unsupported snapshot schema")
        docs = payload["docs"]
        df = Counter(term for doc in docs for term in doc["tokens"])
        self.idf = {term: math.log((len(docs) + 1) / (count + 1)) + 1 for term, count in df.items()}
        self.docs = docs
        self.version = version

    def search(self, text: str = "", image: bytes | None = None, limit: int = 5) -> dict:
        if not text.strip() and image is None:
            raise ValueError("Provide text or image")
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        visual = image_features(image) if image is not None else None
        terms = Counter(tokenize(text))
        query = {term: count * self.idf.get(term, 0) for term, count in terms.items()}
        qnorm = math.sqrt(sum(x * x for x in query.values()))
        results = []
        for doc in self.docs:
            weights = {
                term: (1 + math.log(count)) * self.idf[term]
                for term, count in doc["tokens"].items()
            }
            dnorm = math.sqrt(sum(x * x for x in weights.values()))
            text_score = (
                sum(query.get(term, 0) * weight for term, weight in weights.items())
                / (qnorm * dnorm)
                if qnorm and dnorm
                else 0.0
            )
            image_score = (
                cosine(visual, doc["visual"])
                if visual is not None and doc["visual"] is not None
                else 0.0
            )
            score = (text_score + image_score) / (int(bool(text.strip())) + int(visual is not None))
            if score > 0:
                results.append({"id": doc["id"], "title": doc["title"], "score": round(score, 6)})
        results.sort(key=lambda r: (-r["score"], r["id"]))
        return {"version": self.version, "results": results[:limit]}
