"""Real-model tests. They run only where the pinned checkpoint is cached."""

import io
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from huggingface_hub import try_to_load_from_cache
from PIL import Image

from catalog_search.encoder_process import EncoderProcess, EncoderUnavailableError
from catalog_search.images import InvalidImageError
from catalog_search.model import (
    DIMENSION,
    MODEL_ID,
    MODEL_REVISION,
    model_version,
    read_adapter,
)

needs_model = pytest.mark.skipif(
    not isinstance(
        try_to_load_from_cache(MODEL_ID, "model.safetensors", revision=MODEL_REVISION), str
    ),
    reason="SigLIP 2 checkpoint is not cached",
)

BATCH_CHECK = """
import numpy as np
from PIL import Image
from catalog_search.encoder import Encoder
encoder = Encoder("cpu")
colors = [Image.new("RGB", (64, 64), name) for name in ("red", "blue", "green")]
np.testing.assert_allclose(encoder.images(colors, 2), encoder.images(colors, 1), atol=1e-4)
assert encoder.texts([]).shape == (0, 768)
"""

ADAPTER = Path(__file__).parents[1] / "models/random/epoch-3"
MERGE_CHECK = f"""
from pathlib import Path
import numpy as np
from PIL import Image
from catalog_search.encoder import Encoder
from catalog_search.model import MODEL_VERSION, read_adapter
from catalog_search.training.final import tuned_encoder
folder = Path({str(ADAPTER)!r})
photo = [Image.new("RGB", (64, 64), "red")]
encoder = Encoder("cpu")
original = encoder.texts(["a red square"])
encoder.set_models({{"tuned": read_adapter(folder)}})
encoder.use("tuned")
reference = tuned_encoder(folder, "cpu")
ours, theirs = encoder.texts(["a red square"]), reference.texts(["a red square"])
np.testing.assert_allclose(ours, theirs, atol=1e-5)
np.testing.assert_allclose(encoder.images(photo), reference.images(photo), atol=1e-5)
assert (ours @ original.T).item() < 0.999
encoder.use(MODEL_VERSION)
np.testing.assert_array_equal(encoder.texts(["a red square"]), original)
"""


def png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def encoder():
    process = EncoderProcess("cpu")
    assert process.wait_ready(60)
    yield process
    process.close()


@needs_model
def test_shape_normalization_and_meaning(encoder):
    pairs = [
        encoder.encode(f"a {color} square", png(color), max_pixels=10_000, timeout=60)
        for color in ("red", "blue", "green")
    ]
    texts = np.stack([pair.text for pair in pairs])
    images = np.stack([pair.image for pair in pairs])
    for vectors in (texts, images):
        assert vectors.shape == (3, DIMENSION)
        assert vectors.dtype == np.float32
        assert np.linalg.norm(vectors, axis=1) == pytest.approx(1, abs=1e-5)
    assert (texts @ images.T).argmax(axis=1).tolist() == [0, 1, 2]


@needs_model
def test_image_errors_cross_the_process_boundary(encoder):
    with pytest.raises(InvalidImageError):
        encoder.encode(None, b"broken", max_pixels=10_000, timeout=60)


@needs_model
def test_batching_keeps_order_and_values():
    # Runs in its own process because torch and faiss cannot share one on macOS.
    subprocess.run([sys.executable, "-c", BATCH_CHECK], check=True)


@needs_model
def test_timeout_kills_the_process_and_a_new_one_takes_over():
    process = EncoderProcess("cpu")
    with pytest.raises(EncoderUnavailableError, match="loading"):
        process.encode("lamp", None, max_pixels=1, timeout=60)
    assert process.wait_ready(60)
    with pytest.raises(EncoderUnavailableError, match="in time"):
        process.encode("lamp", None, max_pixels=1, timeout=0.0001)
    assert not process.ready
    assert process.wait_ready(60)
    assert process.encode("lamp", None, max_pixels=1, timeout=60).text.shape == (DIMENSION,)
    process.close()


@needs_model
@pytest.mark.skipif(find_spec("peft") is None, reason="the train group is not installed")
def test_adapter_gives_the_same_vectors_as_the_training_library():
    subprocess.run([sys.executable, "-c", MERGE_CHECK], check=True)


@needs_model
def test_models_live_side_by_side_and_survive_a_restart():
    adapter = read_adapter(ADAPTER)
    tuned = model_version(adapter)
    process = EncoderProcess("cpu")

    def text(**options):
        return process.encode("lamp", None, max_pixels=1, timeout=60, **options).text

    assert process.wait_ready(60)
    original = text()
    process.add_model(tuned, adapter)
    changed = text(model=tuned)
    assert changed @ original < 0.99999
    np.testing.assert_array_equal(text(), original)
    with pytest.raises(EncoderUnavailableError, match="could not be loaded"):
        process.add_model("broken", b"not an adapter")
    np.testing.assert_array_equal(text(model=tuned), changed)
    with pytest.raises(EncoderUnavailableError, match="in time"):
        process.encode("lamp", None, max_pixels=1, timeout=0.0001)
    assert process.wait_ready(60)
    np.testing.assert_allclose(text(model=tuned), changed, atol=1e-5)
    process.close()


def test_search_modules_do_not_load_torch():
    code = (
        "import sys, catalog_search.vectors, catalog_search.encoder_process;"
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
