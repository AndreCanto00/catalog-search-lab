"""Speed, size and accuracy of exact search, HNSW and IVF-PQ in catalogs of growing size.

usage: uv run python experiments/catalog_scale/index.py     Run it with no other load.
"""

import json
import time
from types import SimpleNamespace
from typing import Any

import faiss
import numpy as np
from catalog import HERE, MODEL, NO_CASES, SIZES, WEIGHTS, descriptions, gallery, ids, queries

from catalog_search.engine import CANDIDATES, Engine
from catalog_search.evaluation.harness import environment, percentiles
from catalog_search.vectors import HNSW_EF_SEARCH, build_hnsw, overlap

QUERIES = 1_000
WARMUP = 50
LISTS, CODE_BYTES = 1_024, 96
rows, vectors, texts = queries("fusion")
pick = np.random.default_rng(0).permutation(len(rows))[:QUERIES]
rows, vectors, texts = rows[pick], vectors[pick], [texts[i] for i in pick]


def timed(search: Any) -> tuple[np.ndarray, dict[str, float]]:
    for query in vectors[:WARMUP]:
        search(query)
    found, seconds = [], []
    for query in vectors:
        start = time.perf_counter()
        result = search(query)
        seconds.append(time.perf_counter() - start)
        found.append(result)
    return np.stack(found), percentiles(seconds)


def build(size: int, threads: int) -> tuple[Any, float]:
    faiss.omp_set_num_threads(threads)
    start = time.perf_counter()
    index = build_hnsw(gallery[:size])
    seconds = time.perf_counter() - start
    faiss.omp_set_num_threads(1)
    return index, round(seconds, 1)


def megabytes(index: Any) -> float:
    return round(len(faiss.serialize_index(index)) / 1e6, 1)


out: dict[str, Any] = {}
for size in SIZES:
    data = gallery[:size]
    faiss.omp_set_num_threads(1)
    flat = faiss.IndexFlatIP(data.shape[1])
    flat.add(data)
    exact, exact_time = timed(lambda q, flat=flat: flat.search(q[None], 10)[1][0])
    entry: dict[str, Any] = {"exact": {**exact_time, "file_mb": megabytes(flat)}}
    index, seconds = build(size, 1)  # one thread, as in a release
    entry["hnsw"] = {"build_seconds_1_thread": seconds, "file_mb": megabytes(index)}
    for ef in (64, HNSW_EF_SEARCH, 256):
        index.hnsw.efSearch = ef
        found, speed = timed(lambda q, index=index: index.search(q[None], 10)[1][0])
        entry["hnsw"][f"ef_{ef}"] = {"recall@10": round(overlap(found, exact), 4), **speed}
    index.hnsw.efSearch = HNSW_EF_SEARCH

    # The code of the service, from the fused query vector to the ranked products.
    start = time.perf_counter()
    engine = Engine(
        SimpleNamespace(  # type: ignore[arg-type]
            version="scale",
            metadata=SimpleNamespace(model_version=MODEL, weights=vars(WEIGHTS)),
            items=[
                SimpleNamespace(product_id=i, description=d)
                for i, d in zip(ids[:size], descriptions[:size], strict=True)
            ],
            index=index,
            evaluation=None,
        )
    )
    entry["service"] = {"load_seconds": round(time.perf_counter() - start, 1)}
    stages: dict[str, list[float]] = {"vector_search": [], "rank": [], "total": []}
    for number in range(-WARMUP, len(texts)):
        spent: dict[str, float] = {}
        start = time.perf_counter()
        engine.search(texts[number], vectors[number], None, 10, spent.__setitem__)
        spent["total"] = time.perf_counter() - start
        if number >= 0:
            for stage, value in spent.items():
                stages[stage].append(value)
    entry["service"] |= {stage: percentiles(values) for stage, values in stages.items()}

    if size == SIZES[-1]:
        _, entry["hnsw"]["build_seconds_10_threads"] = build(size, 10)
        faiss.omp_set_num_threads(10)
        start = time.perf_counter()
        ivf = faiss.IndexIVFPQ(
            faiss.IndexFlatIP(data.shape[1]),
            data.shape[1],
            LISTS,
            CODE_BYTES,
            8,
            faiss.METRIC_INNER_PRODUCT,
        )
        ivf.train(data)
        ivf.add(data)
        entry["ivf_pq"] = {
            "build_seconds_10_threads": round(time.perf_counter() - start, 1),
            "file_mb": megabytes(ivf),
        }
        faiss.omp_set_num_threads(1)

        def rescored(query: np.ndarray, ivf: Any = ivf, data: np.ndarray = data) -> np.ndarray:
            candidates = ivf.search(query[None], CANDIDATES)[1][0]
            candidates = candidates[candidates >= 0]
            best = candidates[np.argsort(-(data[candidates] @ query), kind="stable")[:10]]
            return np.pad(best, (0, 10 - len(best)), constant_values=-1)

        for probes in (8, 32, 128):
            ivf.nprobe = probes
            found, speed = timed(rescored)
            entry["ivf_pq"][f"probes_{probes}"] = {
                "recall@10": round(overlap(found, exact), 4),
                **speed,
            }
    out[str(size)] = entry
    print(size, json.dumps(entry), flush=True)

report = {
    "queries": QUERIES,
    "query_set": "fusion, validation",
    "search_threads": 1,
    "size_without_phone_cases": NO_CASES,
    "sizes": out,
    "environment": environment(("numpy", "faiss-cpu")),
}
(HERE / "index.json").write_text(json.dumps(report, indent=1) + "\n")
