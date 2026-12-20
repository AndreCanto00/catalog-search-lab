"""Compare galleries with one or several photos per product on v1 validation, with exact search."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from catalog_search.data.abo import load_manifest
from catalog_search.data.gallery import load_gallery
from catalog_search.evaluation.harness import environment
from catalog_search.evaluation.metrics import ranks_from_scores, summarize
from catalog_search.evaluation.run_learned import IMAGE_WEIGHTS, LEXICAL_WEIGHTS
from catalog_search.evaluation.run_learned import mrr as mrr_of
from catalog_search.model import embedding_dir, model_version, read_adapter
from catalog_search.ranking import fuse
from catalog_search.training.evaluate import HeldOut, mrr, mrr_change

VARIANTS = {"one": 1, "max2": 2, "max3": 3, "max4": 4, "max_all": 99, "mean": 99}

started = time.perf_counter()
benchmark = Path("benchmark")
adapter = read_adapter(Path("models/random/epoch-3"))
folder = embedding_dir(Path("artifacts"), benchmark, adapter)
everything = load_manifest(benchmark)
vectors = {name: np.load(folder / f"{name}.npy") for name in ("gallery_image", "gallery_other")}
queries = {
    name: np.load(folder / f"{name}.npy") for name in ("query_image", "title", "title_other")
}

photos, at = [], 0  # the vectors of each product, main photo first
for row, entry in enumerate(load_gallery(benchmark)):
    more = len(entry.photos) - 1
    photos.append(
        np.concatenate(
            [vectors["gallery_image"][row][None], vectors["gallery_other"][at : at + more]]
        )
    )
    at += more
assert at == len(vectors["gallery_other"])

kept = np.array([row for row, p in enumerate(everything) if p.split == "validation"])
products = [everything[row] for row in kept]
held_out = HeldOut(products)
queries = {name: values[kept] for name, values in queries.items()}


def product_scores(query, variant):
    """Best photo of each product, or the mean vector of its photos."""
    own = [photos[row][: VARIANTS[variant]] for row in kept]
    if variant == "mean":
        means = np.stack([group.mean(axis=0) for group in own])
        return query @ (means / np.linalg.norm(means, axis=1, keepdims=True)).T
    starts = np.cumsum([0, *(len(group) for group in own)])[:-1]
    return np.maximum.reduceat(query @ np.concatenate(own).T, starts, axis=1)


def rank_all(variant, image_weight, lexical_weight, names):
    out = {}
    for name in names:
        rows = held_out.rows[name]
        title = queries["title_other" if name == "text_multilingual" else "title"][rows]
        photo = queries["query_image"][rows]
        query = fuse(
            None if name == "image" else title,
            photo if name in ("image", "fusion") else None,
            image_weight,
        )
        scores = product_scores(query, variant)
        for weight in lexical_weight if isinstance(lexical_weight, list) else [lexical_weight]:
            total = scores + weight * held_out.lexical[name] if name != "image" else scores
            out[name, weight] = ranks_from_scores(total, rows)
    return out


result, ranks = {}, {}
many = np.array([len(photos[row]) > 1 for row in kept])
for variant in VARIANTS:
    grid = {}
    for weight in IMAGE_WEIGHTS:
        for (_, lexical), found in rank_all(variant, weight, LEXICAL_WEIGHTS, ["fusion"]).items():
            grid[weight, lexical] = mrr_of(found)
    image, lexical = max(grid, key=lambda key: grid[key])
    found = rank_all(variant, image, lexical, list(held_out.rows))
    ranks[variant] = {name: values for (name, _), values in found.items()}
    result[variant] = {
        "vectors": int(
            sum(1 if variant == "mean" else min(len(photos[r]), VARIANTS[variant]) for r in kept)
        ),
        "weights": {"image": image, "lexical": lexical},
        "mrr": mrr(ranks[variant]),
        "recall@1": {n: summarize(r)["recall@1"]["value"] for n, r in ranks[variant].items()},
        "recall@10": {n: summarize(r)["recall@10"]["value"] for n, r in ranks[variant].items()},
        "mrr_change_from_one": {
            n: mrr_change(r, ranks["one"][n]) for n, r in ranks[variant].items()
        },
        "photo_mrr_by_photos_in_gallery": {
            "one": mrr_of(ranks[variant]["image"][~many]),
            "several": mrr_of(ranks[variant]["image"][many]),
        },
    }
    print(variant, json.dumps(result[variant]), flush=True)
report = {
    "model": model_version(adapter),
    "protocol": json.loads((benchmark / "v3/protocol.json").read_text()),
    "products": len(products),
    "products_with_one_gallery_photo": int((~many).sum()),
    "variants": result,
    "seconds": round(time.perf_counter() - started, 1),
    "environment": environment(),
}
Path(sys.argv[1]).write_text(json.dumps(report, indent=1) + "\n")
print(report["seconds"], "s")
