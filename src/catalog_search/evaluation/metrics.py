"""Retrieval metrics for queries that each have exactly one relevant product."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from catalog_search.data.schema import Query

DEPTH = 100  # ranks beyond this depth count as not found
BOOTSTRAP_SAMPLES = 1_000

Ranks = npt.NDArray[np.int64]


def rank_of(results: Sequence[str], relevant: str) -> int:
    """Return the 1-based rank of the relevant product, or 0 when it is not in the top DEPTH."""
    top = list(results[:DEPTH])
    return top.index(relevant) + 1 if relevant in top else 0


def ranks_from_scores(scores: npt.NDArray[Any], relevant: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Rank of the relevant column per row; ties go to the lower column, as in exact_search."""
    target = np.take_along_axis(scores, relevant[:, None], axis=1)
    columns = np.arange(scores.shape[1])
    ahead = (scores > target) | ((scores == target) & (columns < relevant[:, None]))
    ranks: Ranks = ahead.sum(axis=1) + 1
    return np.where(ranks <= DEPTH, ranks, 0)


def summarize(ranks: Ranks, seed: int = 0) -> dict[str, Any]:
    """Recall@1, Recall@10 and MRR@100 with 95% percentile-bootstrap intervals over queries."""
    found = ranks > 0
    values = np.stack(
        [
            found & (ranks <= 1),
            found & (ranks <= 10),
            np.divide(1.0, ranks, out=np.zeros(len(ranks)), where=found),
        ]
    ).astype(np.float64)
    generator = np.random.default_rng(seed)
    samples = np.stack(
        [
            values[:, generator.integers(0, len(ranks), len(ranks))].mean(axis=1)
            for _ in range(BOOTSTRAP_SAMPLES)
        ]
    )
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    names = ("recall@1", "recall@10", "mrr@100")
    return {
        "queries": len(ranks),
        **{
            name: {
                "value": round(float(values[i].mean()), 4),
                "ci95": [round(float(low[i]), 4), round(float(high[i]), 4)],
            }
            for i, name in enumerate(names)
        },
    }


def report(queries: Sequence[Query], ranks: Ranks) -> dict[str, Any]:
    """Summarize one query set overall and for each predeclared slice."""
    slices = sorted({name for query in queries for name in query.slices})
    return {
        "all": summarize(ranks),
        "slices": {
            name: summarize(ranks[np.array([name in query.slices for query in queries])])
            for name in slices
        },
    }
