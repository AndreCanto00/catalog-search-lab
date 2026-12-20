"""Search service state: one immutable engine that a background thread replaces."""

import threading
import time
from collections.abc import Sequence
from pathlib import Path

import psycopg
from psycopg_pool import PoolTimeout

from catalog_search.artifacts import InvalidArtifactError, load_artifact
from catalog_search.config import Settings
from catalog_search.encoder_process import EncoderProcess
from catalog_search.engine import Engine, Hit, check_probes
from catalog_search.registry import Registry
from catalog_search.telemetry import SearchRecord, log_event

DATABASE_ERRORS = (psycopg.Error, PoolTimeout)
DATABASE_RETRY_SECONDS = 5.0


class IndexUnavailableError(RuntimeError):
    """No valid artifact has been activated yet."""


class SearchService:
    def __init__(self, settings: Settings, registry: Registry, encoder: EncoderProcess) -> None:
        self.settings = settings
        self.registry = registry
        self.encoder = encoder
        # Requests read this reference once, so each uses one coherent model and index pair.
        self.engine: Engine | None = None
        self.refresh_error: str | None = None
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
            current = self.engine
            if version is not None and (current is None or current.version != version):
                artifact = load_artifact(Path(self.settings.artifact_dir), version)
                check_probes(artifact)
                self.engine = Engine(artifact)
                log_event("index_activated", index_version=version)
            self.refresh_error = None
        except DATABASE_ERRORS:
            self._fail("database unavailable")
        except InvalidArtifactError as error:
            self._fail(str(error))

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
        )
        elapsed = time.perf_counter() - start
        for name, seconds in encoding.seconds.items():
            record.stage(name, seconds, encoding.started_ns.get(name))
        # Waiting for the encoder plus the cost of crossing the process boundary.
        record.stage("encoder_wait", elapsed - sum(encoding.seconds.values()))
        hits = engine.search(text, encoding.text, encoding.image, top_k, record.stage)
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
    def database_ok(self) -> bool:
        down = time.monotonic() < self._database_down_until
        return not down and self.refresh_error != "database unavailable"
