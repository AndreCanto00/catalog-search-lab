"""Search over one artifact: candidate retrieval, exact hybrid scoring, then optional reordering."""

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from catalog_search.artifacts import Artifact, Evaluation, InvalidArtifactError
from catalog_search.baselines import LexicalIndex
from catalog_search.ranking import Weights, fuse
from catalog_search.rerank import PLACES

CANDIDATES = 100  # from each of the vector and lexical indexes
PROBE_DEPTH = 10
PROBE_RECALL = 0.95
WEAK_PERCENTILE = 5

Vectors = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Hit:
    product_id: str
    score: float
    vector_score: float
    lexical_score: float
    rerank_score: float | None = None  # only for the products that were reordered


class Engine:
    """Immutable after construction, so threads can share it without locks."""

    def __init__(self, artifact: Artifact) -> None:
        self.version = artifact.version
        self.model_version = artifact.metadata.model_version
        self.ids = [item.product_id for item in artifact.items]
        self.weights = Weights(**artifact.metadata.weights)
        self.index = artifact.index
        self.gallery: Vectors = artifact.index.reconstruct_n(0, artifact.index.ntotal)
        self.reranker = artifact.reranker
        self.lexical = LexicalIndex([item.description for item in artifact.items])
        self.weak_below = self._weak_limits(artifact.evaluation)

    def _weak_limits(self, known: Evaluation | None) -> dict[str, float]:
        """For each input type, the best similarity that 5% of the release's own queries stay below.

        Scores of two models, or of photos and text, cannot be compared. So the limits come from
        the labeled queries of the same release.
        """
        if known is None:
            return {}
        title, photo = known.title_vectors, known.photo_vectors
        queries = {
            "text": title,
            "image": photo,
            "fusion": fuse(title, photo, self.weights.image),
        }
        return {
            name: float(np.percentile((vectors @ self.gallery.T).max(axis=1), WEAK_PERCENTILE))
            for name, vectors in queries.items()
        }

    def search(
        self,
        text: str | None,
        text_vector: Vectors | None,
        image_vector: Vectors | None,
        depth: int,
        record: Callable[[str, float], None] = lambda stage, seconds: None,
    ) -> list[Hit]:
        start = time.perf_counter()
        query = fuse(text_vector, image_vector, self.weights.image)
        _, found = self.index.search(query[None], min(max(CANDIDATES, depth), len(self.ids)))
        rows = found[0][found[0] >= 0]
        record("vector_search", time.perf_counter() - start)

        start = time.perf_counter()
        lexical = None
        if text and self.weights.lexical:
            lexical = self.lexical.scores(text)
            best = np.argpartition(-lexical, min(CANDIDATES, len(lexical) - 1))[:CANDIDATES]
            rows = np.concatenate([rows, best[lexical[best] > 0]])
        rows = np.unique(rows)
        vector_scores = self.gallery[rows] @ query
        lexical_scores = lexical[rows] if lexical is not None else np.zeros(len(rows), np.float32)
        scores = vector_scores + self.weights.lexical * lexical_scores
        order = np.argsort(-scores, kind="stable")  # rows ascend, so ties go to lower ID
        record("rank", time.perf_counter() - start)

        reranked: list[float] = []
        if self.reranker and text and text_vector is not None and image_vector is not None:
            start = time.perf_counter()
            first = order[:PLACES]
            values = self.reranker.scores(
                image_vector,
                text_vector,
                self.gallery[rows[first]],
                scores[first],
                lexical_scores[first],
            )
            best_first = np.argsort(-values, kind="stable")
            order[: len(first)] = first[best_first]
            reranked = values[best_first].tolist()
            record("rerank", time.perf_counter() - start)
        return [
            Hit(
                self.ids[rows[i]],
                float(scores[i]),
                float(vector_scores[i]),
                float(lexical_scores[i]),
                reranked[place] if place < len(reranked) else None,
            )
            for place, i in enumerate(order[:depth])
        ]


def check_probes(artifact: Artifact) -> float:
    """Release gate: known queries must still find their products through the ANN index."""
    _, found = artifact.index.search(artifact.probe_vectors, PROBE_DEPTH)
    ids = np.array([item.product_id for item in artifact.items])
    hits = [p in ids[row] for p, row in zip(artifact.probe_ids, found, strict=True)]
    recall = float(np.mean(hits))
    if recall < PROBE_RECALL:
        raise InvalidArtifactError(f"Only {recall:.1%} of the known queries found their product")
    return recall
