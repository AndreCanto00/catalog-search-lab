"""Exact reference search and the FAISS HNSW index."""

from typing import Any

import faiss
import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]
Rows = npt.NDArray[np.int64]

HNSW_NEIGHBORS = 32
HNSW_EF_CONSTRUCTION = 200
HNSW_EF_SEARCH = 128


def exact_search(gallery: Vectors, queries: Vectors, depth: int) -> tuple[Vectors, Rows]:
    """Brute-force inner product; ties go to the lower row."""
    scores = queries @ gallery.T
    rows = np.argsort(-scores, axis=1, kind="stable")[:, :depth]
    return np.take_along_axis(scores, rows, axis=1), rows


def build_hnsw(gallery: Vectors) -> Any:
    index = faiss.IndexHNSWFlat(gallery.shape[1], HNSW_NEIGHBORS, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
    index.hnsw.efSearch = HNSW_EF_SEARCH
    index.add(gallery)
    return index


def overlap(found: Rows, reference: Rows) -> float:
    """Candidate recall: share of the exact top-K that the approximate top-K contains."""
    hits = sum(
        len(set(a.tolist()) & set(b.tolist())) for a, b in zip(found, reference, strict=True)
    )
    return hits / reference.size
