"""Run the encoder in a child process.

torch and faiss-cpu each ship their own OpenMP runtime, and on macOS a process that loads both
aborts. A separate process also makes the model timeout real: a stuck call can be killed.
"""

import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures.process import BrokenProcessPool
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from catalog_search.images import decode_image

if TYPE_CHECKING:
    from catalog_search.encoder import Encoder

Vectors = npt.NDArray[np.float32]

_encoder: "Encoder"


class EncoderUnavailableError(RuntimeError):
    """The encoder did not answer in time or its process died."""


def _start(device: str | None) -> None:
    global _encoder
    from catalog_search.encoder import Encoder

    _encoder = Encoder(device)
    _encoder.texts(["warm up"])


def _encode(
    text: str | None, image: bytes | None, max_pixels: int
) -> tuple[Vectors | None, Vectors | None]:
    return (
        _encoder.texts([text])[0] if text is not None else None,
        _encoder.images([decode_image(image, max_pixels)])[0] if image is not None else None,
    )


class EncoderProcess:
    def __init__(self, device: str | None = None) -> None:
        self._device = device
        self._lock = threading.Lock()
        self._pool = self._new_pool()

    def _new_pool(self) -> ProcessPoolExecutor:
        return ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start,
            initargs=(self._device,),
        )

    def encode(
        self, text: str | None, image: bytes | None, *, max_pixels: int, timeout: float
    ) -> tuple[Vectors | None, Vectors | None]:
        pool = self._pool
        try:
            return pool.submit(_encode, text, image, max_pixels).result(timeout)
        except (FutureTimeoutError, BrokenProcessPool) as error:
            self._replace(pool)
            raise EncoderUnavailableError("The encoder did not answer in time") from error

    def _replace(self, failed: ProcessPoolExecutor) -> None:
        with self._lock:
            if self._pool is not failed:
                return  # another request already replaced it
            self._pool = self._new_pool()
        _kill(failed)

    def close(self) -> None:
        self._pool.shutdown(cancel_futures=True)


def _kill(pool: ProcessPoolExecutor) -> None:
    # ProcessPoolExecutor.kill_workers() is public only from Python 3.14.
    for process in list((pool._processes or {}).values()):
        process.kill()
    pool.shutdown(wait=False, cancel_futures=True)
