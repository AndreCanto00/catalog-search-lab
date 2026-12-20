"""Size and latency of the HNSW index with one photo and with all photos of each product."""

import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np

from catalog_search.data.gallery import load_gallery
from catalog_search.evaluation.harness import environment, percentiles
from catalog_search.model import embedding_dir, read_adapter
from catalog_search.vectors import build_hnsw

PRODUCTS = 100  # candidates that the service takes from the index

benchmark = Path("benchmark")
folder = embedding_dir(Path("artifacts"), benchmark, read_adapter(Path("models/random/epoch-3")))
main, other = (np.load(folder / f"{n}.npy") for n in ("gallery_image", "gallery_other"))
query = np.load(folder / "query_image.npy")[:1000]
more = [len(g.photos) - 1 for g in load_gallery(benchmark)]
owner = np.concatenate([np.arange(len(main)), np.repeat(np.arange(len(main)), more)])
everything = np.concatenate([main, other])
out = {}
for name, vectors, depth in (("one", main, 100), ("all", everything, 400)):
    start = time.perf_counter()
    index = build_hnsw(vectors)
    build = time.perf_counter() - start
    faiss.omp_set_num_threads(1)
    own = owner[: len(vectors)]
    order = np.argsort(own, kind="stable")
    starts = np.searchsorted(own[order], np.arange(len(main) + 1))
    seconds, found_products = [], []
    for q in query:
        start = time.perf_counter()
        _, found = index.search(q[None], depth)
        products = np.unique(own[found[0]])
        rows = np.concatenate([order[starts[p] : starts[p + 1]] for p in products])
        sizes = starts[products + 1] - starts[products]
        best = np.maximum.reduceat(vectors[rows] @ q, np.cumsum([0, *sizes[:-1]]))
        np.argsort(-best, kind="stable")[:10]
        seconds.append(time.perf_counter() - start)
        found_products.append(len(products))
    out[name] = {
        "vectors": len(vectors),
        "index_mb": round(len(faiss.serialize_index(index)) / 1e6, 1),
        "build_seconds_all_threads": round(build, 1),
        "search_and_rank": percentiles(seconds),
        "median_products_found": int(np.median(found_products)),
    }
    print(name, out[name], flush=True)
    faiss.omp_set_num_threads(10)
out["environment"] = environment(("numpy", "faiss-cpu"))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
