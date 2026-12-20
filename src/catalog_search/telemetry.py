"""OpenTelemetry traces and metrics, plus one structured log line per search.

Query text and images must never reach this module. It accepts only the fields listed here.
"""

import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import google.auth
from google.auth.transport.requests import AuthorizedSession
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from catalog_search.config import Settings

OTLP_ENDPOINT = "https://telemetry.googleapis.com"
METRIC_SECONDS = 60
# The SDK's default buckets suit milliseconds and would put every request in the first one.
BUCKETS = [0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]

# Best similarity: text finds its product near 0.18, text and photo near 0.6, a photo near 0.9.
SCORE_BUCKETS = [
    *(0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.25, 0.3, 0.4, 0.5, 0.52, 0.54, 0.56, 0.58),
    *(0.6, 0.62, 0.64, 0.66, 0.7, 0.75, 0.8, 0.82, 0.84, 0.86, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98),
]

tracer = trace.get_tracer("catalog_search")
meter = metrics.get_meter("catalog_search")
request_seconds = meter.create_histogram(
    "catalog_search.request.duration", unit="s", explicit_bucket_boundaries_advisory=BUCKETS
)
stage_seconds = meter.create_histogram(
    "catalog_search.stage.duration", unit="s", explicit_bucket_boundaries_advisory=BUCKETS
)
best_scores = meter.create_histogram(
    "catalog_search.result.score", explicit_bucket_boundaries_advisory=SCORE_BUCKETS
)
result_count = meter.create_counter("catalog_search.result.count")
logger = logging.getLogger("catalog_search")
_project: str | None = None  # set while traces are exported


def configure(settings: Settings) -> Callable[[], None]:
    """Set up logs and, if enabled, traces and metrics. Returns a function that flushes them."""
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    if not (settings.trace_console or settings.telemetry_export):
        return lambda: None

    attributes = {"service.name": "catalog-search", "service.instance.id": uuid.uuid4().hex}
    if settings.telemetry_export:
        global _project
        _project = settings.gcp_project
        attributes |= {
            "gcp.project_id": settings.gcp_project or "",
            "cloud.region": settings.gcp_region or "",
            "cloud.platform": "gcp_cloud_run",
            "service.version": os.environ.get("K_REVISION", "local"),
        }
    resource = Resource.create(attributes)
    # Cloud Run marks most requests as not sampled. Traffic is low, so keep every trace.
    traces = TracerProvider(resource=resource, sampler=ALWAYS_ON)
    if settings.trace_console:
        console = ConsoleSpanExporter(formatter=lambda span: span.to_json(None) + "\n")
        traces.add_span_processor(SimpleSpanProcessor(console))
    readers = []
    if settings.telemetry_export:
        traces.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(f"{OTLP_ENDPOINT}/v1/traces", session=_session()))
        )
        exporter = OTLPMetricExporter(f"{OTLP_ENDPOINT}/v1/metrics", session=_session())
        readers.append(PeriodicExportingMetricReader(exporter, METRIC_SECONDS * 1000))
    measures = MeterProvider(readers, resource)
    trace.set_tracer_provider(traces)
    metrics.set_meter_provider(measures)

    def stop() -> None:
        traces.shutdown()
        measures.shutdown()

    return stop


def _session() -> AuthorizedSession:
    """A session that refreshes its own token. Each exporter thread needs its own."""
    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return AuthorizedSession(credentials)  # type: ignore[no-untyped-call]


def _trace_fields(span: trace.Span) -> dict[str, str]:
    """The fields by which Cloud Logging links a log line to its trace."""
    context = span.get_span_context()
    trace_id = trace.format_trace_id(context.trace_id)
    if _project is None:
        return {"trace_id": trace_id}
    return {
        "logging.googleapis.com/trace": f"projects/{_project}/traces/{trace_id}",
        "logging.googleapis.com/spanId": trace.format_span_id(context.span_id),
    }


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
    best_score: float | None = None
    weak: bool | None = None  # None when the release has no labeled queries to set a limit
    language: str = "none"
    stages: dict[str, float] = field(default_factory=dict)
    started_ns: dict[str, int] = field(default_factory=dict)

    def stage(self, name: str, seconds: float, started_ns: int | None = None) -> None:
        """Record a stage. Without a start time, the stage has just ended."""
        self.stages[name] = seconds
        self.started_ns[name] = started_ns or time.time_ns() - int(seconds * 1e9)


@contextmanager
def observe_search(request_id: str, traceparent: str | None = None) -> Iterator[SearchRecord]:
    record = SearchRecord(request_id)
    start = time.perf_counter()
    # Joins the trace that Cloud Run started for this request.
    parent = TraceContextTextMapPropagator().extract({"traceparent": traceparent or ""})
    with tracer.start_as_current_span("search", parent) as span:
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
            quality: dict[str, str | float] = {}
            if record.best_score is not None:
                kind = {
                    "modality": record.modality,
                    "index_version": record.index_version or "none",
                }
                weak = "unknown" if record.weak is None else str(record.weak).lower()
                best_scores.record(record.best_score, kind)
                result_count.add(1, {**kind, "language": record.language, "weak": weak})
                quality = {
                    "best_score": round(record.best_score, 4),
                    "weak": weak,
                    "language": record.language,
                }
            for name, value in record.stages.items():
                stage_seconds.record(value, {"stage": name})
                span.set_attribute(f"stage.{name}.ms", round(value * 1000, 3))
                if name != "encoder_wait":  # a sum of gaps, not one interval
                    begin = record.started_ns[name]
                    tracer.start_span(name, start_time=begin).end(begin + int(value * 1e9))
            if record.status >= 500:
                span.set_status(trace.StatusCode.ERROR, record.outcome)
            span.set_attributes(
                {
                    **labels,
                    **quality,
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
                **_trace_fields(span),
                status=record.status,
                **labels,
                model_version=record.model_version,
                degraded=record.degraded,
                **quality,
                total_ms=round(seconds * 1000, 2),
                stages_ms={name: round(value * 1000, 2) for name, value in record.stages.items()},
            )
