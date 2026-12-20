"""Run the encoder in a child process.

torch and faiss-cpu each ship their own OpenMP runtime, and on macOS a process that loads both
aborts. A separate process also makes the model timeout real: a stuck call can be killed.
"""

import multiprocessing
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from catalog_search.images import decode_image
from catalog_search.model import MODEL_VERSION

if TYPE_CHECKING:
    from catalog_search.encoder import Encoder

Vectors = npt.NDArray[np.float32]

KEPT_ADAPTERS = 3  # the active one, the one before it and one spare
LOAD_SECONDS = 110

_encoder: "Encoder"


class EncoderUnavailableError(RuntimeError):
    """The encoder is starting, timed out or died."""


class EncoderBusyError(RuntimeError):
    """Other requests kept the encoder occupied for the whole queue timeout."""


@dataclass
class Encoding:
    text: Vectors | None = None
    image: Vectors | None = None
    seconds: dict[str, float] = field(default_factory=dict)
    started_ns: dict[str, int] = field(default_factory=dict)  # wall clock, shared by processes


def _start(device: str | None, adapters: Mapping[str, bytes]) -> None:
    global _encoder
    from catalog_search.encoder import Encoder

    _encoder = Encoder(device)
    _encoder.set_models(adapters)
    _encoder.texts(["warm up"])


def _ping() -> None:
    """Completes once the initializer has loaded the model."""


def _set_models(adapters: Mapping[str, bytes]) -> None:
    _encoder.set_models(adapters)


def _encode(text: str | None, image: bytes | None, max_pixels: int, model: str) -> Encoding:
    result = Encoding()
    _encoder.use(model)

    @contextmanager
    def stage(name: str) -> Iterator[None]:
        result.started_ns[name] = time.time_ns()
        start = time.perf_counter()
        yield
        result.seconds[name] = time.perf_counter() - start

    if image is not None:
        with stage("image_decode"):
            decoded = decode_image(image, max_pixels)
        with stage("image_preprocess"):
            inputs = _encoder.image_inputs([decoded])
        with stage("image_inference"):
            result.image = _encoder.run_image(inputs)[0]
    if text is not None:
        with stage("text_preprocess"):
            inputs = _encoder.text_inputs([text])
        with stage("text_inference"):
            result.text = _encoder.run_text(inputs)[0]
    return result


class EncoderProcess:
    """One request at a time. Queueing and model time have separate limits.

    A long queue must not look like a stuck model, because a stuck model gets its process killed.
    """

    def __init__(self, device: str | None = None) -> None:
        self._device = device
        # Bytes and not paths: a replacement process must start even if an artifact is gone.
        self._adapters: dict[str, bytes] = {}
        self._slot = threading.Semaphore(1)
        self._ready = threading.Event()
        self._closed = False
        self._pool = self._start_pool()

    @property
    def ready(self) -> bool:
        return self._ready.is_set()

    def wait_ready(self, timeout: float) -> bool:
        return self._ready.wait(timeout)

    def _start_pool(self) -> ProcessPoolExecutor:
        pool = ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start,
            initargs=(self._device, self._adapters),
        )

        def loaded(future: Future[None]) -> None:
            if not future.cancelled() and future.exception() is None:
                self._ready.set()

        pool.submit(_ping).add_done_callback(loaded)
        return pool

    def add_model(self, version: str, adapter: bytes | None) -> None:
        """Load a model beside the current ones. Requests keep using the model they name."""
        if adapter is None:
            return
        others = [item for item in self._adapters.items() if item[0] != version]
        adapters = {**dict(others[1 - KEPT_ADAPTERS :]), version: adapter}  # most recent last
        if version in self._adapters:
            self._adapters = adapters
            return
        if not self._slot.acquire(timeout=LOAD_SECONDS):
            raise EncoderBusyError("The model is busy")
        try:
            self._pool.submit(_set_models, adapters).result(LOAD_SECONDS)
            self._adapters = adapters
        except BrokenProcessPool as error:
            self._restart()
            raise EncoderUnavailableError("The model process stopped") from error
        except Exception as error:
            raise EncoderUnavailableError("The adapter could not be loaded") from error
        finally:
            self._slot.release()

    def _restart(self) -> None:
        self._ready.clear()
        _kill(self._pool)
        if not self._closed:
            self._pool = self._start_pool()

    def encode(
        self,
        text: str | None,
        image: bytes | None,
        *,
        max_pixels: int,
        timeout: float,
        queue_timeout: float = 60,
        model: str = MODEL_VERSION,
    ) -> Encoding:
        if not self.ready:
            raise EncoderUnavailableError("The model is loading")
        if not self._slot.acquire(timeout=queue_timeout):
            raise EncoderBusyError("The model is busy")
        try:
            if not self.ready:
                raise EncoderUnavailableError("The model is loading")
            return self._pool.submit(_encode, text, image, max_pixels, model).result(timeout)
        except (FutureTimeoutError, BrokenProcessPool) as error:
            self._restart()
            raise EncoderUnavailableError("The model did not answer in time") from error
        finally:
            self._slot.release()

    def close(self) -> None:
        self._closed = True
        self._ready.clear()
        _kill(self._pool)


def _kill(pool: ProcessPoolExecutor) -> None:
    # ProcessPoolExecutor.kill_workers() is public only from Python 3.14.
    for process in list((pool._processes or {}).values()):
        process.kill()
    pool.shutdown(wait=False, cancel_futures=True)
