"""Choose the trigger margin on validation and freeze the difficult-query holdout from test.

The trigger uses only scores, never labels, so selecting test queries with it leaks nothing.
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from catalog_search.artifacts import CatalogItem, build_artifact, load_artifact
from catalog_search.data.abo import load_manifest, stable_hash
from catalog_search.data.queries import load_queries
from catalog_search.data.schema import Product, Query
from catalog_search.engine import Engine
from catalog_search.evaluation.metrics import DEPTH, rank_of
from catalog_search.model import embedding_dir
from catalog_search.ranking import Weights

TRIGGER_SHARE = 0.25  # flag the quarter of validation text queries with the smallest margins
SIZES = {"validation": 100, "test": 200}
TEXT_SETS = ("text", "text_multilingual")


def split_engine(split: str, products: list[Product], artifacts: Path, benchmark: Path) -> Engine:
    """An engine whose catalog is one benchmark split."""
    rows = [row for row, p in enumerate(products) if p.split == split]
    gallery = np.load(embedding_dir(artifacts, benchmark) / "gallery_image.npy")[rows]
    locked = json.loads(Path("results/learned_validation.json").read_text())["weights"]["hybrid"]
    items = [
        CatalogItem(
            product_id=p.product_id,
            title=p.title,
            product_type=p.product_type,
            description=p.description,
            image_path=p.gallery_image.path,
        )
        for p in (products[row] for row in rows)
    ]
    with tempfile.TemporaryDirectory() as folder:
        version = build_artifact(
            Path(folder), items, gallery, Weights(**locked), "0" * 64, gallery[:1], []
        )
        return Engine(load_artifact(Path(folder), version))


def main() -> None:
    benchmark, artifacts = Path("benchmark"), Path("artifacts")
    products = load_manifest(benchmark)
    row_of = {p.product_id: row for row, p in enumerate(products)}
    folder = embedding_dir(artifacts, benchmark)
    vectors = {
        "text": np.load(folder / "title.npy"),
        "text_multilingual": np.load(folder / "title_other.npy"),
    }
    queries = [q for q in load_queries(benchmark) if q.query_set in TEXT_SETS]
    output: dict[str, Any] = {"trigger_share": TRIGGER_SHARE}
    margin = 0.0
    for split, size in SIZES.items():
        engine = split_engine(split, products, artifacts, benchmark)
        selected = [q for q in queries if q.split == split]
        margins, ranks = [], []
        for q in selected:
            vector = vectors[q.query_set][row_of[q.product_id]]
            hits = engine.search(q.text, vector, None, DEPTH)
            margins.append(hits[0].score - hits[1].score)
            ranks.append(rank_of([h.product_id for h in hits], q.product_id))
        if split == "validation":
            margin = round(float(np.quantile(margins, TRIGGER_SHARE)), 5)
            output["margin"] = margin
        hard = np.array(margins) < margin
        first = np.array(ranks) == 1
        candidates = [q for q, flag in zip(selected, hard, strict=True) if flag]
        candidates.sort(key=lambda q: stable_hash("hard", q.query_id))
        chosen: list[Query] = sorted(candidates[:size], key=lambda q: q.query_id)
        output[split] = {
            "text_queries": len(selected),
            "flagged": int(hard.sum()),
            "recall@1_flagged": round(float(first[hard].mean()), 4),
            "recall@1_not_flagged": round(float(first[~hard].mean()), 4),
            "query_ids": [q.query_id for q in chosen],
        }
        print(split, {k: v for k, v in output[split].items() if k != "query_ids"})
    path = benchmark / "hard_queries.json"
    if path.exists() and json.loads(path.read_text()) != output:
        raise ValueError("Selection differs from the frozen hard_queries.json")
    path.write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main()
