"""Fusion of text, image and lexical evidence into one ranking."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Weights:
    """Chosen on the validation split; see results/learned_validation.json."""

    image: float  # share of the photo in the fused query vector
    lexical: float  # weight of the TF-IDF cosine added to the vector cosine


def fuse(text: Vectors | None, image: Vectors | None, image_weight: float) -> Vectors:
    """Combine query embeddings. A missing input leaves the other one unchanged.

    The gallery holds one vector per product, so the score of the fused vector is the weighted
    sum of the two cosines, up to a constant factor. One index search serves every input type.
    """
    if text is None or image is None:
        only = text if text is not None else image
        if only is None:
            raise ValueError("Provide text, an image or both")
        return only
    mixed = image_weight * image + (1 - image_weight) * text
    fused: Vectors = (mixed / np.linalg.norm(mixed, axis=-1, keepdims=True)).astype(np.float32)
    return fused
