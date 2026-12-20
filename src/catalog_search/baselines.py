"""Transparent retrieval baselines: TF-IDF over text and an RGB histogram over photos."""

import io
import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from PIL import Image

TOKEN = re.compile(r"\w+")
Scores = npt.NDArray[np.float32]


def tokenize(value: str) -> list[str]:
    return TOKEN.findall(value.casefold())


class LexicalIndex:
    """Cosine similarity of log-TF x IDF vectors, stored as an inverted index."""

    def __init__(self, documents: Sequence[str]) -> None:
        self.size = len(documents)
        counts = [Counter(tokenize(document)) for document in documents]
        frequency = Counter(term for count in counts for term in count)
        self.idf = {t: math.log((self.size + 1) / (n + 1)) + 1 for t, n in frequency.items()}
        postings: defaultdict[str, list[tuple[int, float]]] = defaultdict(list)
        for row, count in enumerate(counts):
            weights = {t: (1 + math.log(n)) * self.idf[t] for t, n in count.items()}
            norm = math.sqrt(sum(w * w for w in weights.values()))
            for term, weight in weights.items():
                postings[term].append((row, weight / norm))
        self.postings = {
            term: (
                np.array([row for row, _ in entries], dtype=np.int64),
                np.array([weight for _, weight in entries], dtype=np.float32),
            )
            for term, entries in postings.items()
        }

    def scores(self, text: str) -> Scores:
        query = {
            term: (1 + math.log(count)) * self.idf[term]
            for term, count in Counter(tokenize(text)).items()
            if term in self.idf
        }
        result = np.zeros(self.size, dtype=np.float32)
        norm = math.sqrt(sum(weight * weight for weight in query.values()))
        for term, weight in query.items():
            rows, weights = self.postings[term]
            result[rows] += weights * (weight / norm)
        return result


def color_histogram(data: bytes) -> Scores:
    """Return 8 bins per RGB channel, normalized to unit length."""
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail((128, 128))
        pixels = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    bins = np.concatenate([np.bincount(pixels[:, c] >> 5, minlength=8) for c in range(3)])
    normalized: Scores = (bins / np.linalg.norm(bins)).astype(np.float32)
    return normalized


def top(scores: Scores, ids: npt.NDArray[np.str_], depth: int) -> list[str]:
    """Rank positive scores from high to low; ties go to the lower product ID.

    `ids` must be sorted, so that the stable sort resolves ties by product ID.
    """
    order = np.argsort(-scores, kind="stable")[:depth]
    return [str(ids[row]) for row in order if scores[row] > 0]
