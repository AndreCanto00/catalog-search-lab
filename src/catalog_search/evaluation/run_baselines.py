"""Evaluate the lexical and histogram baselines on one split of the frozen protocol."""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from catalog_search.baselines import LexicalIndex, color_histogram, top
from catalog_search.data.abo import load_manifest
from catalog_search.data.queries import freeze_queries, load_queries
from catalog_search.data.schema import Query
from catalog_search.evaluation.harness import environment, load_test, peak_memory_mb
from catalog_search.evaluation.metrics import DEPTH, rank_of, report

FUSION_WEIGHTS = [round(w, 1) for w in np.arange(0.1, 1.0, 0.1)]  # weight of the text score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--text-weight", type=float, help="required for test; tuned on validation")
    parser.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    parser.add_argument("--images", type=Path, default=Path("data/abo/images/small"))
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if (options.split == "test") != (options.text_weight is not None):
        parser.error("--text-weight is required for test and not allowed for validation")

    all_products = load_manifest(options.benchmark)
    protocol = freeze_queries(options.benchmark, all_products)
    products = [p for p in all_products if p.split == options.split]
    queries = [q for q in load_queries(options.benchmark) if q.split == options.split]
    ids = np.array([p.product_id for p in products])

    start = time.perf_counter()
    lexical = LexicalIndex([p.description for p in products])
    lexical_seconds = time.perf_counter() - start
    start = time.perf_counter()
    gallery = np.stack(
        [color_histogram((options.images / p.gallery_image.path).read_bytes()) for p in products]
    )
    histogram_seconds = time.perf_counter() - start

    def search(query: Query, weight: float) -> list[str]:
        text = lexical.scores(query.text) if query.text else None
        image = None
        if query.image_path:
            image = gallery @ color_histogram((options.images / query.image_path).read_bytes())
        if text is not None and image is not None:
            return top(weight * text + (1 - weight) * image, ids, DEPTH)
        scores = text if text is not None else image
        assert scores is not None  # noqa: S101 - check_integrity rejects empty queries
        return top(scores, ids, DEPTH)

    def ranks(selected: list[Query], weight: float) -> Any:
        return np.array([rank_of(search(q, weight), q.product_id) for q in selected])

    fusion = [q for q in queries if q.query_set == "fusion"]
    sweep = {}
    weight = options.text_weight
    if weight is None:
        sweep = {
            w: float((1 / r[r > 0]).sum() / len(r))
            for w in FUSION_WEIGHTS
            for r in [ranks(fusion, w)]
        }
        weight = max(sweep, key=lambda w: sweep[w])

    quality = {}
    for name in sorted({q.query_set for q in queries}):
        selected = [q for q in queries if q.query_set == name]
        quality[name] = report(selected, ranks(selected, weight))
    latency = {
        name: load_test(
            lambda q: search(q, weight), [q for q in queries if q.query_set == name][:500], 1
        )
        for name in ("text", "image", "fusion")
    }
    result = {
        "system": "baseline: TF-IDF title to description, RGB histogram photo to photo",
        "split": options.split,
        "gallery_products": len(products),
        "protocol": protocol,
        "parameters": {"fusion_text_weight": weight, "fusion_mrr_by_text_weight": sweep},
        "quality": quality,
        "performance": {
            "note": "In-process, includes photo read and decode; no HTTP.",
            "latency": latency,
            "build_seconds": {
                "lexical": round(lexical_seconds, 3),
                "histogram": round(histogram_seconds, 3),
            },
            "histogram_bytes": gallery.nbytes,
            "lexical_bytes": sum(r.nbytes + w.nbytes for r, w in lexical.postings.values()),
            "peak_memory_mb": peak_memory_mb(),
        },
        "environment": environment(),
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(json.dumps(result, indent=1) + "\n")
    for name, summary in quality.items():
        print(name, {k: v["value"] for k, v in summary["all"].items() if k != "queries"})
    print("text weight", weight, "latency", latency)


if __name__ == "__main__":
    main()
