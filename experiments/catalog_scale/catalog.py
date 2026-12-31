"""The nested catalogs and the validation queries, shared by quality.py and index.py."""

import gzip
import json
from pathlib import Path

import numpy as np

from catalog_search.data.abo import EXCLUDED_TYPES, load_manifest
from catalog_search.model import embedding_dir, model_version, read_adapter
from catalog_search.ranking import Weights, fuse

HERE = Path(__file__).parent
ADDED = Path("artifacts/catalog_scale")
WEIGHTS = Weights(**json.loads(Path("results/training/selection.json").read_text())["weights"])
QUERY_SETS = ("image", "text", "text_multilingual", "fusion")

benchmark = load_manifest(Path("benchmark"))
adapter = read_adapter(Path("models/random/epoch-3"))
MODEL = model_version(adapter)
folder = embedding_dir(Path("artifacts"), Path("benchmark"), adapter)
with gzip.open(ADDED / "products.jsonl.gz", "rt", encoding="utf-8") as lines:
    added = [json.loads(line) for line in lines]

ids = [p.product_id for p in benchmark] + [p["product_id"] for p in added]
descriptions = [p.description for p in benchmark] + [p["description"] for p in added]
titles = [p.title for p in benchmark]
types = [p.product_type for p in benchmark] + [p["product_type"] for p in added]
paths = [p.gallery_image.path for p in benchmark] + [p["path"] for p in added]
gallery = np.concatenate([np.load(folder / "gallery_image.npy"), np.load(ADDED / "vectors.npy")])
assert len(ids) == len(set(ids)) == len(gallery) == len(descriptions)

NO_CASES = len(benchmark) + sum(p["product_type"] not in EXCLUDED_TYPES for p in added)
SIZES = (len(benchmark), 20_000, NO_CASES, len(ids))
assert not EXCLUDED_TYPES & set(types[:NO_CASES])
assert set(types[NO_CASES:]) <= EXCLUDED_TYPES

_vectors = {n: np.load(folder / f"{n}.npy") for n in ("query_image", "title", "title_other")}


def queries(name: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Rows of the right products, fused query vectors and query texts of one query set."""
    rows = np.array(
        [
            row
            for row, p in enumerate(benchmark)
            if p.split == "validation" and (name != "text_multilingual" or p.title_other)
        ]
    )
    other = name == "text_multilingual"
    title = None if name == "image" else _vectors["title_other" if other else "title"][rows]
    photo = _vectors["query_image"][rows] if name in ("image", "fusion") else None
    texts = [(benchmark[r].title_other if other else benchmark[r].title) or "" for r in rows]
    return rows, fuse(title, photo, WEIGHTS.image), texts
