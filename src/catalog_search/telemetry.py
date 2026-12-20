"""OpenTelemetry traces and metrics, plus one structured log line per search.

Query text and images must never reach this module. It accepts only the fields listed here.
"""

import json
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from opentelemetry import metrics, trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

tracer = trace.get_tracer("catalog_search")
meter = metrics.get_meter("catalog_search")
request_seconds = meter.create_histogram("catalog_search.request.duration", unit="s")
stage_seconds = meter.create_histogram("catalog_search.stage.duration", unit="s")
logger = logging.getLogger("catalog_search")


def configure(trace_console: bool) -> None:
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    if trace_console:
        provider = TracerProvider(resource=Resource.create({"service.name": "catalog-search"}))
        provider.add_span_processor(
            SimpleSpanProcessor(
                ConsoleSpanExporter(formatter=lambda span: span.to_json(None) + "\n")
            )
        )
        trace.set_tracer_provider(provider)


def log_event(event: str, severity: str = "INFO", **fields: object) -> None:
    logger.info(json.dumps({"severity": severity, "event": event, **fields}))


@dataclass
class SearchRecord:
    """Everything that telemetry may know about one search."""

    request_id: str
    modality: str = "none"
    outcome: str = "internal_error"
    status: int = 500
    index_version: str | None = None
    model_version: str | None = None
    degraded: bool = False
    stages: dict[str, float] = field(default_factory=dict)

    def stage(self, name: str, seconds: float) -> None:
        self.stages[name] = seconds


@contextmanager
def observe_search(request_id: str) -> Iterator[SearchRecord]:
    record = SearchRecord(request_id)
    start = time.perf_counter()
    with tracer.start_as_current_span("search") as span:
        try:
            yield record
        finally:
            seconds = time.perf_counter() - start
            labels = {
                "outcome": record.outcome,
                "modality": record.modality,
                "index_version": record.index_version or "none",
            }
            request_seconds.record(seconds, labels)
            for name, value in record.stages.items():
                stage_seconds.record(value, {"stage": name})
                span.set_attribute(f"stage.{name}.ms", round(value * 1000, 3))
            span.set_attributes(
                {
                    **labels,
                    "request_id": request_id,
                    "model_version": record.model_version or "none",
                    "http.response.status_code": record.status,
                    "degraded": record.degraded,
                }
            )
            log_event(
                "search",
                "ERROR" if record.status >= 500 else "INFO",
                request_id=request_id,
                status=record.status,
                **labels,
                model_version=record.model_version,
                degraded=record.degraded,
                total_ms=round(seconds * 1000, 2),
                stages_ms={name: round(value * 1000, 2) for name, value in record.stages.items()},
            )
