"""Evaluate SigLIP 2 retrieval: exact search, FAISS HNSW, fusion and lexical hybrid.

On validation the script sweeps the weights and writes them to the result. On test it takes them
from the validation result, so test labels cannot influence any choice.
"""

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from catalog_search.artifacts import CatalogItem, build_artifact, load_artifact
from catalog_search.baselines import LexicalIndex
from catalog_search.data.abo import load_manifest
from catalog_search.data.queries import freeze_queries, load_queries
from catalog_search.data.schema import Query
from catalog_search.engine import Engine
from catalog_search.evaluation.harness import environment, percentiles
from catalog_search.evaluation.metrics import DEPTH, rank_of, report, summarize
from catalog_search.model import MODEL_VERSION, embedding_dir
from catalog_search.ranking import Weights, fuse
from catalog_search.vectors import build_hnsw, exact_search, overlap

IMAGE_WEIGHTS = [round(w, 1) for w in np.arange(0.1, 1.0, 0.1)]
LEXICAL_WEIGHTS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
EF_SEARCH = [16, 32, 64, 128, 256]


def ranks_from_scores(scores: np.ndarray, relevant: np.ndarray) -> np.ndarray:
    """Rank of the relevant column per row; ties go to the lower column, as in exact_search."""
    target = np.take_along_axis(scores, relevant[:, None], axis=1)
    columns = np.arange(scores.shape[1])
    ahead = (scores > target) | ((scores == target) & (columns < relevant[:, None]))
    ranks = ahead.sum(axis=1) + 1
    return np.where(ranks <= DEPTH, ranks, 0)


def mrr(ranks: np.ndarray) -> float:
    return float(summarize(ranks)["mrr@100"]["value"])


def ann_tradeoff(gallery: np.ndarray, queries: np.ndarray, depth: int = 10) -> dict[str, Any]:
    """Candidate recall and single-thread search time of HNSW against exact search."""
    import faiss

    faiss.omp_set_num_threads(1)
    _, reference = exact_search(gallery, queries, depth)
    flat = faiss.IndexFlatIP(gallery.shape[1])
    flat.add(gallery)

    def timed(index: Any) -> tuple[np.ndarray, dict[str, float]]:
        rows, seconds = [], []
        for query in queries:
            start = time.perf_counter()
            _, found = index.search(query[None], depth)
            seconds.append(time.perf_counter() - start)
            rows.append(found[0])
        return np.stack(rows), percentiles(seconds)

    flat_rows, flat_time = timed(flat)
    start = time.perf_counter()
    hnsw = build_hnsw(gallery)
    build_seconds = time.perf_counter() - start
    sweep = {}
    for ef in EF_SEARCH:
        hnsw.hnsw.efSearch = ef
        rows, latency = timed(hnsw)
        sweep[ef] = {"candidate_recall@10": round(overlap(rows, reference), 4), **latency}
    return {
        "gallery_vectors": len(gallery),
        "queries": len(queries),
        "threads": 1,
        "exact_faiss_flat": {
            "candidate_recall@10": round(overlap(flat_rows, reference), 4),
            **flat_time,
        },
        "hnsw_by_ef_search": sweep,
        "hnsw_build_seconds": round(build_seconds, 2),
        "flat_bytes": len(faiss.serialize_index(flat)),
        "hnsw_bytes": len(faiss.serialize_index(hnsw)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--weights-from", type=Path, help="validation result; required for test")
    parser.add_argument("--benchmark", type=Path, default=Path("benchmark"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if (options.split == "test") != (options.weights_from is not None):
        parser.error("--weights-from is required for test and not allowed for validation")

    everything = load_manifest(options.benchmark)
    protocol = freeze_queries(options.benchmark, everything)
    folder = embedding_dir(options.artifacts, options.benchmark)
    vectors = {path.stem: np.load(path) for path in sorted(folder.glob("*.npy"))}
    kept = [row for row, p in enumerate(everything) if p.split == options.split]
    gallery = vectors["gallery_image"][kept]
    position = {everything[row].product_id: column for column, row in enumerate(kept)}
    source_row = {p.product_id: row for row, p in enumerate(everything)}
    lexical = LexicalIndex([everything[row].description for row in kept])
    queries = [q for q in load_queries(options.benchmark) if q.split == options.split]
    by_set = {
        name: [q for q in queries if q.query_set == name] for name in {q.query_set for q in queries}
    }

    def embed(query: Query) -> tuple[np.ndarray | None, np.ndarray | None]:
        row = source_row[query.product_id]
        title = "title_other" if query.query_set == "text_multilingual" else "title"
        return (
            vectors[title][row] if query.text else None,
            vectors["query_image"][row] if query.image_path else None,
        )

    def vector_scores(selected: list[Query], image_weight: float) -> np.ndarray:
        fused = np.stack([fuse(*embed(q), image_weight) for q in selected])
        scores: np.ndarray = fused @ gallery.T
        return scores

    def lexical_scores(selected: list[Query]) -> np.ndarray:
        return np.stack(
            [
                lexical.scores(q.text) if q.text else np.zeros(len(gallery), np.float32)
                for q in selected
            ]
        )

    relevant = {n: np.array([position[q.product_id] for q in s]) for n, s in by_set.items()}
    lexical_by_set = {name: lexical_scores(selected) for name, selected in by_set.items()}

    tuning: dict[str, Any] = {}
    if options.weights_from:
        locked = json.loads(options.weights_from.read_text())["weights"]
        dense_weight, weights = locked["dense_image"], Weights(**locked["hybrid"])
    else:
        fusion, target = by_set["fusion"], relevant["fusion"]
        dense = {w: vector_scores(fusion, w) for w in IMAGE_WEIGHTS}
        grid = {
            (w, x): mrr(ranks_from_scores(dense[w] + x * lexical_by_set["fusion"], target))
            for w in IMAGE_WEIGHTS
            for x in LEXICAL_WEIGHTS
        }
        dense_weight = max(IMAGE_WEIGHTS, key=lambda w: grid[w, 0.0])
        weights = Weights(*max(grid, key=lambda key: grid[key]))
        tuning = {
            "selection_metric": "fusion MRR@100",
            "grid": [{"image": w, "lexical": x, "mrr": v} for (w, x), v in grid.items()],
        }

    systems = {"dense": Weights(dense_weight, 0.0), "hybrid": weights}
    quality: dict[str, Any] = {name: {} for name in ("lexical", *systems)}
    for name, selected in sorted(by_set.items()):
        if name != "image":
            quality["lexical"][name] = report(
                selected, ranks_from_scores(lexical_by_set[name], relevant[name])
            )
        for system, w in systems.items():
            scores = vector_scores(selected, w.image) + w.lexical * lexical_by_set[name]
            quality[system][name] = report(selected, ranks_from_scores(scores, relevant[name]))

    # The same two-stage code that the service runs, on an artifact for this split.
    with tempfile.TemporaryDirectory() as folder_name:
        items = [
            CatalogItem(
                product_id=p.product_id,
                title=p.title,
                product_type=p.product_type,
                description=p.description,
                image_path=p.gallery_image.path,
            )
            for p in (everything[row] for row in kept)
        ]
        version = build_artifact(
            Path(folder_name), items, gallery, weights, protocol["manifest_sha256"], gallery[:1], []
        )
        engine = Engine(load_artifact(Path(folder_name), version))
    quality["served"] = {}
    for name, selected in sorted(by_set.items()):
        ranks = [
            rank_of([h.product_id for h in engine.search(q.text, *embed(q), DEPTH)], q.product_id)
            for q in selected
        ]
        quality["served"][name] = report(selected, np.array(ranks))

    sample = by_set["fusion"][:500]
    fused = np.stack([fuse(*embed(q), weights.image) for q in sample])
    result = {
        "model": MODEL_VERSION,
        "split": options.split,
        "gallery_products": len(gallery),
        "protocol": protocol,
        "weights": {"dense_image": dense_weight, "hybrid": vars(weights)},
        "tuning": tuning,
        "quality": quality,
        "ann": {
            "split_gallery": ann_tradeoff(gallery, fused),
            "all_products_gallery": ann_tradeoff(vectors["gallery_image"], fused),
        },
        "environment": environment(("numpy", "faiss-cpu", "torch", "transformers")),
    }
    options.output.write_text(json.dumps(result, indent=1) + "\n")
    for system, sets in quality.items():
        for name, summary in sets.items():
            print(
                system,
                name,
                {k: summary["all"][k]["value"] for k in ("recall@1", "recall@10", "mrr@100")},
            )
    print(result["weights"])
    print(json.dumps(result["ann"], indent=1))


if __name__ == "__main__":
    main()
