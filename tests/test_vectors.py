import io

import numpy as np
import pytest
from PIL import Image

from catalog_search.images import InvalidImageError, decode_image
from catalog_search.ranking import fuse
from catalog_search.vectors import build_hnsw, exact_search, overlap


def unit(rows, dimension=32, seed=0):
    values = np.random.default_rng(seed).normal(size=(rows, dimension)).astype(np.float32)
    return values / np.linalg.norm(values, axis=1, keepdims=True)


def encoded(image, kind="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, kind)
    return buffer.getvalue()


def test_exact_search_known_neighbors():
    gallery = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    scores, rows = exact_search(gallery, np.array([[1, 0]], dtype=np.float32), 3)
    assert rows.tolist() == [[0, 2, 1]]
    assert scores[0] == pytest.approx([1, 0.6, 0])


def test_hnsw_agrees_with_exact_search():
    gallery = unit(2_000)
    queries = unit(50, seed=1)
    scores, rows = exact_search(gallery, queries, 10)
    found_scores, found = build_hnsw(gallery).search(queries, 10)
    assert overlap(found, rows) > 0.95
    assert found_scores[:, 0] == pytest.approx(scores[:, 0], abs=1e-5)


def test_overlap():
    assert overlap(np.array([[1, 2]]), np.array([[2, 3]])) == 0.5


def test_fusion_score_is_a_weighted_sum_and_handles_missing_input():
    text, image, gallery = unit(1), unit(1, seed=1), unit(5, seed=2)
    fused = fuse(text, image, 0.3)
    expected = 0.3 * image @ gallery.T + 0.7 * text @ gallery.T
    assert np.argsort(fused @ gallery.T).tolist() == np.argsort(expected).tolist()
    assert np.linalg.norm(fused) == pytest.approx(1)
    assert fuse(text, None, 0.3) is text
    assert fuse(None, image, 0.3) is image
    with pytest.raises(ValueError, match="Provide"):
        fuse(None, None, 0.3)


@pytest.mark.parametrize("data", [b"", b"not an image", encoded(Image.new("RGB", (9, 9)))[:40]])
def test_corrupt_images_are_rejected(data):
    with pytest.raises(InvalidImageError):
        decode_image(data)


def test_pixel_limit_and_format_allowlist():
    with pytest.raises(InvalidImageError, match="pixels"):
        decode_image(encoded(Image.new("L", (200, 200))), max_pixels=39_999)
    with pytest.raises(InvalidImageError):
        decode_image(encoded(Image.new("RGB", (4, 4)), "GIF"))
    assert decode_image(encoded(Image.new("L", (4, 4)))).mode == "RGB"
