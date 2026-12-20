"""Release gate: a candidate must not rank worse than the version that is being served.

Both artifacts hold the same labeled queries, each embedded with its own model. So the gate compares
model, index and fusion weights together, and needs no model in memory.
"""

from dataclasses import dataclass

import numpy as np

from catalog_search.artifacts import Artifact, InvalidArtifactError
from catalog_search.engine import Engine
from catalog_search.evaluation.metrics import DEPTH, rank_of

ALLOWED_LOSS = 0.01  # MRR, for each query type
SHARED_QUERIES = 0.25  # part of the candidate's queries that the active version must also have


@dataclass(frozen=True)
class Change:
    queries: int
    active: float  # MRR@100
    candidate: float


def compare(candidate: Artifact, active: Artifact) -> dict[str, Change]:
    """MRR of both versions on their shared queries, by query type.

    Ranks count only products in both catalogs. Otherwise a larger catalog would look worse.
    """
    new, old = candidate.evaluation, active.evaluation
    if new is None or old is None:
        raise InvalidArtifactError("Both versions need evaluation queries")
    catalog = {i.product_id for i in candidate.items} & {i.product_id for i in active.items}
    old_rows = {str(product): row for row, product in enumerate(old.product_ids)}
    rows = [
        (row, old_rows[product])
        for row, product in enumerate(new.product_ids.tolist())
        if product in old_rows and product in catalog
    ]
    if not rows or len(rows) < SHARED_QUERIES * len(new.product_ids):
        raise InvalidArtifactError("The two versions share too few evaluation queries")

    def reciprocal_ranks(artifact: Artifact, side: int) -> dict[str, list[float]]:
        engine, data = Engine(artifact), artifact.evaluation
        assert data is not None  # noqa: S101 - checked above
        out: dict[str, list[float]] = {"photo": [], "title": [], "both": [], "other_language": []}
        for pair in rows:
            row = pair[side]
            title, other = str(data.titles[row]), str(data.titles_other[row])
            photo_vector, title_vector = data.photo_vectors[row], data.title_vectors[row]
            queries = {
                "photo": (None, None, photo_vector),
                "title": (title, title_vector, None),
                "both": (title, title_vector, photo_vector),
            }
            if other:
                queries["other_language"] = (other, data.title_other_vectors[row], None)
            for name, query in queries.items():
                found = [h.product_id for h in engine.search(*query, 2 * DEPTH)]
                rank = rank_of([p for p in found if p in catalog], str(data.product_ids[row]))
                out[name].append(1 / rank if rank else 0.0)
        return out

    after, before = reciprocal_ranks(candidate, 0), reciprocal_ranks(active, 1)
    return {
        name: Change(len(values), float(np.mean(before[name])), float(np.mean(values)))
        for name, values in after.items()
        if values
    }


def check_quality(changes: dict[str, Change]) -> None:
    worse = [n for n, c in changes.items() if c.candidate < c.active - ALLOWED_LOSS]
    if worse:
        raise InvalidArtifactError(f"Ranks worse than the active version for: {', '.join(worse)}")
