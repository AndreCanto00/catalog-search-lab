"""Run the encoder in a child process.

torch and faiss-cpu each ship their own OpenMP runtime, and on macOS a process that loads both
aborts. A separate process also makes the model timeout real: a stuck call can be killed.
"""

import multiprocessing
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from catalog_search.images import InvalidImageError, decode_image
from catalog_search.model import MODEL_VERSION, ExportedFiles

if TYPE_CHECKING:
    from catalog_search.encoder import Encoder
    from catalog_search.exported import ExportedEncoder

Vectors = npt.NDArray[np.float32]
# How to load a model: the base (None), an adapter for it, or a complete exported model.
Source = bytes | ExportedFiles | None

KEPT_MODELS = 3  # the active one, the one before it and one spare
LOAD_SECONDS = 110

_models: "Models"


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


@dataclass(frozen=True)
class Query:
    text: str | None
    image: bytes | None
    max_pixels: int


class Models:
    """The models that the child process holds. torch is loaded only if one of them needs it."""

    def __init__(self, device: str | None, threads: int | None = None) -> None:
        self._device, self._threads = device, threads
        self._torch: Encoder | None = None
        self._exported: dict[str, ExportedEncoder] = {}

    def set(self, sources: Mapping[str, Source]) -> None:
        files = {v: s for v, s in sources.items() if isinstance(s, ExportedFiles)}
        if len(files) < len(sources):
            adapters = {v: s for v, s in sources.items() if isinstance(s, bytes)}
            self._base().set_models(adapters)
        kept = {v: e for v, e in self._exported.items() if v in files}
        for version, source in files.items():
            if version not in kept:
                from catalog_search.exported import ExportedEncoder

                kept[version] = ExportedEncoder(source, self._threads)
        self._exported = kept

    def use(self, version: str) -> "Encoder | ExportedEncoder":
        if version in self._exported:
            return self._exported[version]
        encoder = self._base()
        encoder.use(version)
        return encoder

    def _base(self) -> "Encoder":
        if self._torch is None:
            from catalog_search.encoder import Encoder

            self._torch = Encoder(self._device)
        return self._torch


def _start(device: str | None, threads: int | None, sources: Mapping[str, Source]) -> None:
    global _models
    _models = Models(device, threads)
    _models.set(sources)


def _ping() -> None:
    """Completes once the initializer has loaded the models."""


def _set_models(sources: Mapping[str, Source]) -> None:
    _models.set(sources)


def _encode(queries: Sequence[Query], model: str) -> list[Encoding | InvalidImageError]:
    """Embed all photos in one step, then all texts. A bad photo fails only its own query."""
    encoder: Any = _models.use(model)
    found: list[Encoding | InvalidImageError] = [Encoding() for _ in queries]

    @contextmanager
    def stage(name: str, rows: Sequence[int]) -> Iterator[None]:
        started, start = time.time_ns(), time.perf_counter()
        yield
        seconds = time.perf_counter() - start
        for row in rows:  # each query waited for the whole step
            if isinstance(result := found[row], Encoding):
                result.started_ns[name], result.seconds[name] = started, seconds

    photos = {}
    for row, query in enumerate(queries):
        if query.image is not None:
            try:
                with stage("image_decode", [row]):
                    photos[row] = decode_image(query.image, query.max_pixels)
            except InvalidImageError as error:
                found[row] = error
    texts = {
        row: query.text
        for row, query in enumerate(queries)
        if query.text is not None and isinstance(found[row], Encoding)
    }

    def embed(kind: str, items: Mapping[int, Any]) -> None:
        if not items:
            return
        rows = list(items)
        with stage(f"{kind}_preprocess", rows):
            inputs = getattr(encoder, f"{kind}_inputs")(list(items.values()))
        with stage(f"{kind}_inference", rows):
            vectors = getattr(encoder, f"run_{kind}")(inputs)
        for row, vector in zip(rows, vectors, strict=True):
            setattr(found[row], kind, vector)

    embed("image", photos)
    embed("text", texts)
    return found


@dataclass(eq=False)
class _Job:
    query: Query
    model: str
    started: bool = False
    outcome: Encoding | Exception | None = None


class EncoderProcess:
    """One batch at a time. Queueing and model time have separate limits.

    A long queue must not look like a stuck model, because a stuck model gets its process killed.

    While a batch runs, new requests wait. When it ends, the oldest one takes the next ones along,
    up to `max_batch`. Nobody waits for a batch to fill, so a single client sees no delay.
    """

    def __init__(
        self, device: str | None = None, max_batch: int = 1, threads: int | None = None
    ) -> None:
        self._device, self._threads = device, threads
        self._max_batch = max_batch
        # Adapters are bytes and not paths, so a replacement process does not need the artifact.
        # Exported models are too large for that and are read from the artifact again.
        self._sources: dict[str, Source] = {}
        self._turn = threading.Condition()
        self._busy = False
        self._waiting: list[_Job] = []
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
            initargs=(self._device, self._threads, self._sources),
        )

        def loaded(future: Future[None]) -> None:
            if not future.cancelled() and future.exception() is None:
                self._ready.set()

        pool.submit(_ping).add_done_callback(loaded)
        return pool

    def add_model(self, version: str, source: Source) -> None:
        """Load a model beside the current ones. Requests keep using the model they name."""
        others = [item for item in self._sources.items() if item[0] != version]
        sources = {**dict(others[1 - KEPT_MODELS :]), version: source}  # most recent last
        if version in self._sources:
            self._sources = sources
            return
        with self._turn:
            if not self._turn.wait_for(lambda: not self._busy, LOAD_SECONDS):
                raise EncoderBusyError("The model is busy")
            self._busy = True
        try:
            self._pool.submit(_set_models, sources).result(LOAD_SECONDS)
            self._sources = sources
        except BrokenProcessPool as error:
            self._restart()
            raise EncoderUnavailableError("The model process stopped") from error
        except Exception as error:
            raise EncoderUnavailableError("The model could not be loaded") from error
        finally:
            self._release()

    def _release(self) -> None:
        with self._turn:
            self._busy = False
            self._turn.notify_all()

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
        job = _Job(Query(text, image, max_pixels), model)
        with self._turn:
            self._waiting.append(job)
            in_time = self._turn.wait_for(
                lambda: job.started or (not self._busy and self._waiting[0] is job), queue_timeout
            )
            if not in_time:
                self._waiting.remove(job)
                self._turn.notify_all()  # the next one may be first now
                raise EncoderBusyError("The model is busy")
            if job.started:  # another request took this one along
                self._turn.wait_for(lambda: job.outcome is not None)
                batch = []
            else:
                same = [other for other in self._waiting if other.model == model and other != job]
                batch = [job, *same[: self._max_batch - 1]]
                for member in batch:
                    member.started = True
                    self._waiting.remove(member)
                self._busy = True
        if batch:
            self._run(batch, timeout)
        if isinstance(job.outcome, Encoding):
            return job.outcome
        raise job.outcome or EncoderUnavailableError("The model call failed")

    def _run(self, batch: list[_Job], timeout: float) -> None:
        outcomes: Sequence[Encoding | Exception]
        try:
            if not self.ready:
                raise EncoderUnavailableError("The model is loading")
            queries = [job.query for job in batch]
            outcomes = self._pool.submit(_encode, queries, batch[0].model).result(timeout)
        except (FutureTimeoutError, BrokenProcessPool):
            self._restart()
            outcomes = [EncoderUnavailableError("The model did not answer in time") for _ in batch]
        except Exception as error:
            outcomes = [error] * len(batch)
        with self._turn:
            for job, outcome in zip(batch, outcomes, strict=True):
                job.outcome = outcome
        self._release()

    def close(self) -> None:
        self._closed = True
        self._ready.clear()
        _kill(self._pool)


def _kill(pool: ProcessPoolExecutor) -> None:
    # ProcessPoolExecutor.kill_workers() is public only from Python 3.14.
    for process in list((pool._processes or {}).values()):
        process.kill()
    pool.shutdown(wait=False, cancel_futures=True)
