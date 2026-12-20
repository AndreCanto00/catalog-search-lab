"""Real-model tests. They run only where the pinned checkpoint is cached."""

import io
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from huggingface_hub import try_to_load_from_cache
from PIL import Image

from catalog_search.encoder_process import (
    EncoderBusyError,
    EncoderProcess,
    EncoderUnavailableError,
    Encoding,
)
from catalog_search.images import InvalidImageError
from catalog_search.model import (
    DIMENSION,
    MODEL_ID,
    MODEL_REVISION,
    MODEL_VERSION,
    ExportedFiles,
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


@needs_model
def test_a_bad_photo_does_not_fail_its_batch():
    process = EncoderProcess("cpu", max_batch=8)
    assert process.wait_ready(60)
    process.add_model(MODEL_VERSION, None)
    queries = [(f"a {c} square", png(c)) for c in ("red", "blue", "green")]
    queries += [("a lamp", None), (None, png("red")), ("a red square", b"broken")]

    def ask(query):
        try:
            return process.encode(*query, max_pixels=10_000, timeout=60)
        except InvalidImageError as error:
            return error

    alone = [ask(query) for query in queries]
    with ThreadPoolExecutor(len(queries)) as pool:
        together = list(pool.map(ask, queries))
    process.close()
    assert isinstance(together[-1], InvalidImageError)
    for one, other in zip(alone[:-1], together[:-1], strict=True):
        for kind in ("text", "image"):
            a, b = getattr(one, kind), getattr(other, kind)
            assert (a is None) == (b is None)
            if a is not None:
                np.testing.assert_allclose(a, b, atol=1e-4)


class HeldPool:
    """Stands in for the child process. It answers when the test says so."""

    def __init__(self):
        self.calls = []

    def submit(self, function, queries, model):
        self.calls.append((queries, model, Future()))
        return self.calls[-1][2]

    def answer(self, call):
        queries, _, future = self.calls[call]
        future.set_result([Encoding(text=query.text) for query in queries])


def wait_for(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.005)


def test_waiting_requests_share_the_next_batch_of_their_model(monkeypatch):
    held = HeldPool()
    monkeypatch.setattr(EncoderProcess, "_start_pool", lambda self: held)
    process = EncoderProcess(max_batch=3)
    process._ready.set()

    def ask(text, model="m", queue_timeout=5):
        return process.encode(
            text, None, max_pixels=1, timeout=5, queue_timeout=queue_timeout, model=model
        ).text

    with ThreadPoolExecutor(8) as pool:
        first = pool.submit(ask, "first")
        wait_for(lambda: held.calls)  # a single request starts at once
        late = []
        for n in range(4):
            late.append(pool.submit(ask, f"m{n}"))
            wait_for(lambda n=n: len(process._waiting) == n + 1)
        other = pool.submit(ask, "other", "another model")
        wait_for(lambda: len(process._waiting) == 5)
        with pytest.raises(EncoderBusyError):
            ask("impatient", queue_timeout=0.01)
        for call in range(4):
            wait_for(lambda call=call: len(held.calls) > call)
            assert len(held.calls) == call + 1  # never two batches at once
            held.answer(call)
        assert first.result() == "first"
        assert [f.result() for f in late] == ["m0", "m1", "m2", "m3"]
        assert other.result() == "other"
    batches = [[query.text for query in queries] for queries, _, _ in held.calls]
    assert batches == [["first"], ["m0", "m1", "m2"], ["m3"], ["other"]]  # oldest first
    assert not process._waiting


EXPORTED = Path(__file__).parents[1] / "artifacts/exported-int8"


@needs_model
@pytest.mark.skipif(not EXPORTED.exists(), reason="run python -m catalog_search.export first")
def test_exported_model_is_close_to_the_original_and_survives_a_restart():
    adapter = read_adapter(ADAPTER)
    process = EncoderProcess("cpu", threads=2)
    assert process.wait_ready(60)
    process.add_model("tuned", adapter)
    process.add_model("exported", ExportedFiles.inside(EXPORTED))

    def both(model):
        return process.encode("a red lamp", png("red"), max_pixels=10_000, timeout=60, model=model)

    reference, exported = both("tuned"), both("exported")
    assert exported.text @ reference.text > 0.998
    assert exported.image @ reference.image > 0.998
    with pytest.raises(EncoderUnavailableError, match="in time"):
        process.encode("lamp", None, max_pixels=1, timeout=0.0001)
    assert process.wait_ready(60)
    np.testing.assert_allclose(both("exported").text, exported.text, atol=1e-5)
    process.close()


def test_search_modules_do_not_load_torch():
    code = (
        "import sys, catalog_search.vectors, catalog_search.encoder_process;"
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
