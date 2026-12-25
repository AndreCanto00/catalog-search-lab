"""Embed held-out products with any encoder and rank them as the service does, with exact search."""

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import numpy.typing as npt

from catalog_search.baselines import LexicalIndex
from catalog_search.data.queries import build_queries
from catalog_search.data.schema import Product, Query
from catalog_search.encoder import Encoder
from catalog_search.evaluation.metrics import Ranks, ranks_from_scores, summarize
from catalog_search.images import decode_image
from catalog_search.ranking import Weights, fuse

Vectors = npt.NDArray[np.float32]
QUERY_SETS = ("image", "text", "text_multilingual", "fusion")


def embed_products(
    encoder: Encoder, products: Sequence[Product], images: Path
) -> dict[str, Vectors]:
    def photos(paths: Iterable[str]) -> Vectors:
        parts = []
        with ThreadPoolExecutor() as pool:
            for group in batched(paths, 512):
                parts.append(
                    encoder.images(
                        pool.map(lambda p: decode_image((images / p).read_bytes()), group)
                    )
                )
        return np.concatenate(parts)

    return {
        "query_image": photos(p.query_image.path for p in products),
        "gallery_image": photos(p.gallery_image.path for p in products),
        "title": encoder.texts([p.title for p in products]),
        "title_other": encoder.texts([p.title_other or "" for p in products]),
    }


class HeldOut:
    """Ranks every query of some products against their gallery, for given vectors and weights."""

    def __init__(self, products: Sequence[Product]) -> None:
        rows = {p.product_id: row for row, p in enumerate(products)}
        lexical = LexicalIndex([p.description for p in products])
        everything = build_queries(list(products))
        self.queries: dict[str, list[Query]] = {
            name: [q for q in everything if q.query_set == name] for name in QUERY_SETS
        }
        self.rows = {n: np.array([rows[q.product_id] for q in s]) for n, s in self.queries.items()}
        self.lexical = {
            name: np.stack([lexical.scores(q.text) for q in selected if q.text])
            for name, selected in self.queries.items()
            if name != "image"
        }

    def ranks(self, vectors: dict[str, Vectors], weights: Weights) -> dict[str, Ranks]:
        out = {}
        for name, rows in self.rows.items():
            title = vectors["title_other" if name == "text_multilingual" else "title"][rows]
            photo = vectors["query_image"][rows]
            query = fuse(
                None if name == "image" else title,
                photo if name in ("image", "fusion") else None,
                weights.image,
            )
            scores = query @ vectors["gallery_image"].T
            if name in self.lexical:
                scores = scores + weights.lexical * self.lexical[name]
            out[name] = ranks_from_scores(scores, rows)
        return out


def mrr(ranks: dict[str, Ranks]) -> dict[str, float]:
    """MRR@100 of each query set and their plain mean, the number used to choose a model."""
    values = {name: float(summarize(r)["mrr@100"]["value"]) for name, r in ranks.items()}
    return {**values, "mean": round(float(np.mean(list(values.values()))), 4)}


def reciprocal(ranks: Ranks) -> npt.NDArray[np.float64]:
    return np.divide(1.0, ranks, out=np.zeros(len(ranks)), where=ranks > 0)


def mrr_change(new: Ranks, old: Ranks, samples: int = 2_000) -> list[float]:
    """Change in MRR@100 with a 95% bootstrap interval over the same queries."""
    return interval(reciprocal(new) - reciprocal(old), samples)


def interval(change: npt.NDArray[np.float64], samples: int = 2_000) -> list[float]:
    """Mean of a change per query with its 95% bootstrap interval."""
    rng = np.random.default_rng(0)
    means = [change[rng.integers(0, len(change), len(change))].mean() for _ in range(samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(x), 4) for x in (change.mean(), low, high)]
