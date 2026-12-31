"""Reorder the first products of a photo and title search with three small networks.

The networks compare the query photo and title with the main photo of a product. They run in NumPy,
because the server process holds FAISS and must not load torch (see encoder_process). Training and
the test on unused products are in experiments/rerank.
"""

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
from safetensors import SafetensorError
from safetensors.numpy import load

from catalog_search.model import DIMENSION

PLACES = 10  # the networks learned to order the first 10 products of a search
SHARED, HIDDEN = 64, 128
WIDTH = 4 + 4 * SHARED
# The first axis is the network. Names are those of the training code.
SHAPES: Mapping[str, tuple[int, ...]] = {
    "mean": (4,),
    "spread": (4,),
    "photo.weight": (SHARED, DIMENSION),
    "photo.bias": (SHARED,),
    "text.weight": (SHARED, DIMENSION),
    "text.bias": (SHARED,),
    "decide.0.weight": (WIDTH,),
    "decide.0.bias": (WIDTH,),
    "decide.2.weight": (HIDDEN, WIDTH),
    "decide.2.bias": (HIDDEN,),
    "decide.5.weight": (1, HIDDEN),
    "decide.5.bias": (1,),
}

Array = npt.NDArray[np.float32]


def _gelu(x: Array) -> Array:
    """x times the normal distribution function (Abramowitz and Stegun 7.1.26, error 1.5e-7)."""
    z = np.abs(x) / np.sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    series = t * (
        0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf = np.sign(x) * (1 - series * np.exp(-z * z))
    return np.asarray(x * (1 + erf) / 2, np.float32)


class Reranker:
    """Immutable after construction, so threads can share it without locks."""

    def __init__(self, data: bytes) -> None:
        try:
            self._w = load(data)
        except SafetensorError as error:
            raise ValueError("The re-ranker file cannot be read") from error
        counts = {len(value) for value in self._w.values() if value.ndim}
        shapes = {name: value.shape[1:] for name, value in self._w.items()}
        if shapes != dict(SHAPES) or len(counts) != 1 or 0 in counts:
            raise ValueError("The re-ranker has unexpected weights")
        if not all(np.isfinite(value).all() for value in self._w.values()):
            raise ValueError("The re-ranker has weights that are not finite")

    def _shared(self, name: str, vectors: Array) -> Array:
        """Networks x rows x SHARED, each row with length 8."""
        w = self._w
        out = vectors @ w[f"{name}.weight"].transpose(0, 2, 1) + w[f"{name}.bias"][:, None]
        return np.asarray(8 * out / np.linalg.norm(out, axis=-1, keepdims=True), np.float32)

    def scores(
        self, photo: Array, title: Array, products: Array, search: Array, words: Array
    ) -> Array:
        """One number from 0 to 1 per product: the mean of the networks. Higher is better.

        `search` and `words` are the hybrid score and the word score of each product.
        """
        w = self._w
        numbers = np.stack([search, words, products @ photo, products @ title], axis=1)
        parts = [(numbers - w["mean"][:, None]) / w["spread"][:, None]]
        candidate = self._shared("photo", products)
        for query in (self._shared("photo", photo[None]), self._shared("text", title[None])):
            parts += [query * candidate / 8, np.abs(query - candidate)]
        x = np.concatenate(parts, axis=-1)
        x = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        x = x * w["decide.0.weight"][:, None] + w["decide.0.bias"][:, None]
        x = _gelu(x @ w["decide.2.weight"].transpose(0, 2, 1) + w["decide.2.bias"][:, None])
        x = x @ w["decide.5.weight"].transpose(0, 2, 1) + w["decide.5.bias"][:, None]
        return np.asarray((1 / (1 + np.exp(-x[..., 0]))).mean(axis=0), np.float32)
