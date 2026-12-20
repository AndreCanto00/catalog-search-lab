"""Search service state: one immutable engine that a background thread replaces."""

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import psycopg
from psycopg_pool import PoolTimeout

from catalog_search.artifacts import Artifact, InvalidArtifactError, load_artifact
from catalog_search.config import Settings
from catalog_search.encoder_process import (
    LOAD_SECONDS,
    EncoderBusyError,
    EncoderProcess,
    EncoderUnavailableError,
)
from catalog_search.engine import Engine, Hit, check_probes
from catalog_search.images import MAX_PIXELS, InvalidImageError
from catalog_search.language import detect
from catalog_search.registry import Registry
from catalog_search.telemetry import SearchRecord, log_event

DATABASE_ERRORS = (psycopg.Error, PoolTimeout)
DATABASE_RETRY_SECONDS = 5.0
SAME_VECTOR = 0.99999  # cosine; CPU and GPU agree to 0.9999999, two models at most to 0.9998
# An exported model is identified by its checksum, so this only has to find a broken runtime. Its
# rounding may differ between processors.
SAME_EXPORTED_VECTOR = 0.995


class IndexUnavailableError(RuntimeError):
    """No valid artifact has been activated yet."""


class SearchService:
    def __init__(self, settings: Settings, registry: Registry, encoder: EncoderProcess) -> None:
        self.settings = settings
        self.registry = registry
        self.encoder = encoder
        # Requests read this reference once. It names the index and the model that made it, and the
        # encoder uses the model that each request names, so the two can never be mixed.
        self.engine: Engine | None = None
        self.refresh_error: str | None = None
        self._nothing_active = False  # the registry answered, and no release is active
        self._database_down_until = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._refresh_loop, daemon=True)

    def start(self) -> None:
        self.refresh()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def _refresh_loop(self) -> None:
        while not self._stop.wait(self.settings.refresh_seconds):
            self.refresh()

    def refresh(self) -> None:
        """Follow the registry. On any failure, keep serving the engine already in memory."""
        try:
            version = self.registry.active_version()
            self._nothing_active = version is None
            current = self.engine
            if version is not None and (current is None or current.version != version):
                artifact = load_artifact(Path(self.settings.artifact_dir), version)
                check_probes(artifact)
                engine = Engine(artifact)
                self._load_model(artifact)
                self.engine = engine
                log_event(
                    "index_activated", index_version=version, model_version=engine.model_version
                )
            self.refresh_error = None
        except DATABASE_ERRORS:
            self._fail("database unavailable")
        except (
            InvalidArtifactError,
            InvalidImageError,
            EncoderUnavailableError,
            EncoderBusyError,
        ) as error:
            self._fail(str(error))

    def _load_model(self, artifact: Artifact) -> None:
        """Load the release's model and prove that it makes the vectors stored in the release."""
        model = artifact.metadata.model_version
        self.encoder.wait_ready(LOAD_SECONDS)
        self.encoder.add_model(model, artifact.exported or artifact.adapter)
        limit = SAME_EXPORTED_VECTOR if artifact.exported else SAME_VECTOR
        known = artifact.evaluation
        if known is None:
            return
        made = self.encoder.encode(
            str(known.titles[0]),
            known.first_photo.tobytes(),
            max_pixels=MAX_PIXELS,
            timeout=LOAD_SECONDS,
            queue_timeout=LOAD_SECONDS,
            model=model,
        )
        pairs = ((made.text, known.title_vectors[0]), (made.image, known.photo_vectors[0]))
        cosines = [float(np.dot(a, b)) if a is not None else 0.0 for a, b in pairs]
        log_event("model_checked", model_version=model, cosines=cosines)
        if min(cosines) < limit:
            raise InvalidArtifactError("The model does not reproduce the vectors of this index")

    def _fail(self, reason: str) -> None:
        if reason != self.refresh_error:
            log_event("refresh_failed", "ERROR", reason=reason)
        self.refresh_error = reason

    def search(
        self, text: str | None, image: bytes | None, top_k: int, record: SearchRecord
    ) -> tuple[Engine, list[Hit]]:
        engine = self.engine
        if engine is None:
            raise IndexUnavailableError("No index is active")
        record.index_version = engine.version
        record.model_version = engine.model_version
        start = time.perf_counter()
        encoding = self.encoder.encode(
            text,
            image,
            max_pixels=self.settings.max_image_pixels,
            timeout=self.settings.model_timeout_seconds,
            queue_timeout=self.settings.queue_timeout_seconds,
            model=engine.model_version,
        )
        elapsed = time.perf_counter() - start
        for name, seconds in encoding.seconds.items():
            record.stage(name, seconds, encoding.started_ns.get(name))
        # Waiting for the encoder plus the cost of crossing the process boundary.
        record.stage("encoder_wait", elapsed - sum(encoding.seconds.values()))
        hits = engine.search(text, encoding.text, encoding.image, top_k, record.stage)
        record.best_score = max(hit.vector_score for hit in hits)
        if (limit := engine.weak_below.get(record.modality)) is not None:
            record.weak = record.best_score < limit
        record.language = detect(text) if text else "none"
        return engine, hits

    def describe(
        self, version: str, ids: Sequence[str], record: SearchRecord
    ) -> dict[str, dict[str, str]] | None:
        """Product metadata, or None while the database is unavailable."""
        if time.monotonic() < self._database_down_until:
            return None
        start = time.perf_counter()
        try:
            return self.registry.products(version, ids)
        except DATABASE_ERRORS:
            # Skip the database for a while, so an outage does not slow every request.
            self._database_down_until = time.monotonic() + DATABASE_RETRY_SECONDS
            log_event("database_unavailable", "ERROR")
            return None
        finally:
            record.stage("metadata", time.perf_counter() - start)

    @property
    def admits_traffic(self) -> bool:
        """Whether a starting server may take requests.

        The first deployment has no release yet. It must start anyway, or nothing could be promoted
        to it. Any other server waits for its index, also when it cannot ask which one is active.
        """
        return self.encoder.ready and (self.engine is not None or self._nothing_active)

    @property
    def database_ok(self) -> bool:
        down = time.monotonic() < self._database_down_until
        return not down and self.refresh_error != "database unavailable"
