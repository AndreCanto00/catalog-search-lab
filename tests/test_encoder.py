"""Real-model tests. They run only where the pinned checkpoint is cached."""

import numpy as np
import pytest
from huggingface_hub import try_to_load_from_cache
from PIL import Image

from catalog_search.encoder import DIMENSION, MODEL_ID, MODEL_REVISION, Encoder

pytestmark = pytest.mark.skipif(
    not isinstance(
        try_to_load_from_cache(MODEL_ID, "model.safetensors", revision=MODEL_REVISION), str
    ),
    reason="SigLIP 2 checkpoint is not cached",
)


@pytest.fixture(scope="module")
def encoder():
    return Encoder("cpu")


def test_shape_normalization_and_order(encoder):
    colors = [Image.new("RGB", (64, 64), name) for name in ("red", "blue", "green")]
    images = encoder.images(colors, batch=2)
    texts = encoder.texts(["a red square", "a blue square", "a green square"], batch=2)
    for vectors in (images, texts):
        assert vectors.shape == (3, DIMENSION)
        assert vectors.dtype == np.float32
        assert np.linalg.norm(vectors, axis=1) == pytest.approx(1, abs=1e-5)
    # Batching must not change the order or the values.
    assert images == pytest.approx(encoder.images(colors, batch=1), abs=1e-4)
    assert (texts @ images.T).argmax(axis=1).tolist() == [0, 1, 2]


def test_empty_input(encoder):
    assert encoder.texts([]).shape == (0, DIMENSION)
