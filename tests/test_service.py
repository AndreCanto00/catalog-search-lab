import base64
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import make_artifact, unit
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from PIL import Image

from catalog_search import telemetry
from catalog_search.app import create_app
from catalog_search.artifacts import artifact_path, load_artifact
from catalog_search.cli import promote
from catalog_search.config import Settings
from catalog_search.encoder_process import EncoderBusyError, EncoderUnavailableError, Encoding
from catalog_search.images import decode_image
from catalog_search.model import MODEL_VERSION
from catalog_search.registry import Registry
from catalog_search.service import SearchService

VECTORS = unit(50)
SECRET = "zanzibar"


class FakeEncoder:
    """Maps the text 'N ...' to the gallery vector of product N, and any photo to product 3."""

    ready = True
    failure = None

    def encode(self, text, image, *, max_pixels, timeout, queue_timeout):
        if self.failure:
            raise self.failure
        if image is not None:
            decode_image(image, max_pixels)
        return Encoding(
            VECTORS[int(text.split()[0])] if text else None,
            VECTORS[3] if image is not None else None,
            {"text_inference": 1e-6},
            {"text_inference": time.time_ns()},
        )


def photo(size=(8, 8)):
    buffer = io.BytesIO()
    Image.new("RGB", size).save(buffer, "PNG")
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def stack(tmp_path, database):
    settings = Settings(
        environment="test",
        artifact_dir=tmp_path,
        refresh_seconds=0.02,
        max_image_bytes=20_000,
        max_image_pixels=10_000,
    )
    registry = Registry(database.url, timeout=1)
    service = SearchService(settings, registry, FakeEncoder())
    with TestClient(create_app(settings, service), raise_server_exceptions=False) as client:
        client.settings, client.registry, client.service = settings, registry, service
        yield client
    service.stop()
    registry.close()


@pytest.fixture
def live(stack):
    version = make_artifact(stack.settings.artifact_dir)
    promote(stack.settings, stack.registry, version)
    stack.service.start()
    stack.version = version
    return stack


def wait_for(condition, seconds=5):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


def test_search_returns_products_and_both_versions(live):
    for body, expected in [
        ({"text": "7 lamp"}, "P0007"),
        ({"image_base64": photo()}, "P0003"),
        ({"text": "3 lamp", "image_base64": photo(), "top_k": 2}, "P0003"),
    ]:
        response = live.post("/v1/search", json=body)
        data = response.json()
        assert response.status_code == 200
        assert data["results"][0]["product_id"] == expected
        assert data["results"][0]["title"] == f"Item {int(expected[1:])}"
        assert (data["index_version"], data["model_version"]) == (live.version, MODEL_VERSION)
        assert data["request_id"] == response.headers["X-Request-ID"]
        assert len(data["results"]) == body.get("top_k", 10)
        assert data["degraded"] == []
        assert "vector_search;dur=" in response.headers["Server-Timing"]


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ("[]", 422, "invalid_request"),
        ("{", 422, "invalid_request"),
        ("{}", 422, "invalid_request"),
        ('{"text": 5}', 422, "invalid_request"),
        ('{"text": "   "}', 422, "invalid_request"),
        ('{"text": "1", "top_k": true}', 422, "invalid_request"),
        ('{"text": "1", "top_k": 0}', 422, "invalid_request"),
        ('{"text": "1", "top_k": 51}', 422, "invalid_request"),
        ('{"text": "1", "limit": 5}', 422, "invalid_request"),
        (json.dumps({"text": "1" * 501}), 422, "invalid_request"),
        ('{"image_base64": "@@"}', 422, "invalid_request"),
        ('{"image_base64": "AAAA"}', 422, "invalid_image"),
        (json.dumps({"image_base64": photo((101, 100))}), 422, "invalid_image"),
        (json.dumps({"image_base64": "A" * 26_700}), 413, "payload_too_large"),
        (json.dumps({"image_base64": "A" * 40_000}), 413, "payload_too_large"),
    ],
)
def test_bad_requests_return_the_error_schema(live, body, status, code):
    response = live.post("/v1/search", content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == status
    failure = response.json()["error"]
    assert failure["code"] == code
    assert failure["request_id"] == response.headers["X-Request-ID"]


def test_validation_errors_do_not_echo_input(live):
    response = live.post("/v1/search", json={"text": "1", "top_k": SECRET})
    assert response.status_code == 422
    assert SECRET not in response.text


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (EncoderUnavailableError("The model did not answer in time"), 503, "model_unavailable"),
        (EncoderBusyError("The model is busy"), 503, "overloaded"),
        (RuntimeError(SECRET), 500, "internal_error"),
    ],
)
def test_model_failures(live, failure, status, code):
    live.service.encoder.failure = failure
    response = live.post("/v1/search", json={"text": "1"})
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert SECRET not in response.text
    assert ("Retry-After" in response.headers) == (status == 503)


def test_no_active_index_is_not_ready(stack):
    stack.service.start()
    assert stack.get("/healthz").status_code == 200
    assert stack.get("/readyz").status_code == 503
    response = stack.post("/v1/search", json={"text": "1"})
    assert (response.status_code, response.json()["error"]["code"]) == (503, "index_unavailable")


def test_corrupt_candidate_is_never_activated(live):
    bad = make_artifact(live.settings.artifact_dir, seed=9)
    (artifact_path(live.settings.artifact_dir, bad) / "index.faiss").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        promote(live.settings, live.registry, bad)
    assert live.registry.active_version() == live.version


def test_artifact_damaged_after_activation_keeps_the_old_engine(live):
    artifact_dir = live.settings.artifact_dir
    bad = make_artifact(artifact_dir, seed=9)
    live.registry.register(load_artifact(artifact_dir, bad))
    (artifact_path(artifact_dir, bad) / "index.faiss").write_bytes(b"damaged")
    live.registry.activate(bad)
    wait_for(lambda: live.service.refresh_error)
    ready = live.get("/readyz")
    assert ready.status_code == 200
    assert "checksum" in ready.json()["refresh_error"]
    assert live.post("/v1/search", json={"text": "1"}).json()["index_version"] == live.version


def test_products_missing_from_metadata_are_returned_without_a_title(live):
    with live.registry.pool.connection() as connection:
        connection.execute("DELETE FROM products WHERE product_id = 'P0007'")
    first = live.post("/v1/search", json={"text": "7"}).json()["results"][0]
    assert (first["product_id"], first["title"]) == ("P0007", None)


def test_database_outage_degrades_and_recovers(live, database, monkeypatch):
    monkeypatch.setattr("catalog_search.service.DATABASE_RETRY_SECONDS", 0.2)
    database.stop()
    try:
        data = live.post("/v1/search", json={"text": "7"}).json()
        assert data["results"][0]["product_id"] == "P0007"
        assert data["results"][0]["title"] is None
        assert data["degraded"] == ["product_metadata"]
        start = time.monotonic()
        live.post("/v1/search", json={"text": "7"})
        assert time.monotonic() - start < 0.5  # the outage does not slow every request
        assert live.get("/readyz").json()["database"] == "unavailable"
        assert live.get("/readyz").status_code == 200
    finally:
        database.start()

    def recovered():
        return live.post("/v1/search", json={"text": "7"}).json()["degraded"] == []

    wait_for(recovered, 15)


def test_activation_and_rollback_under_concurrent_reads(live):
    """Each response must come from exactly one artifact while versions change."""
    artifact_dir = live.settings.artifact_dir
    second = make_artifact(artifact_dir, prefix="Q")
    prefix = {live.version: "P", second: "Q"}
    stop = threading.Event()
    seen = set()

    def read():
        count = 0
        while not stop.is_set():
            response = live.post("/v1/search", json={"text": "7", "top_k": 5})
            assert response.status_code == 200
            data = response.json()
            version = data["index_version"]
            seen.add(version)
            for row in data["results"]:
                assert row["product_id"].startswith(prefix[version])
                assert row["title"] is not None
            count += 1
        return count

    with ThreadPoolExecutor(4) as pool:
        readers = [pool.submit(read) for _ in range(4)]
        try:
            promote(live.settings, live.registry, second)
            wait_for(lambda: live.service.engine.version == second)
            time.sleep(0.1)
            assert live.registry.rollback() == live.version
            wait_for(lambda: live.service.engine.version == live.version)
            time.sleep(0.1)
        finally:
            stop.set()
        assert sum(reader.result() for reader in readers) > 20
    assert seen == set(prefix)


def test_traces_and_logs_have_versions_and_stages_but_no_payload(live, monkeypatch, caplog):
    exporter = InMemorySpanExporter()
    # As in production: the caller below does not ask for a sample, like most Cloud Run requests.
    provider = TracerProvider(sampler=ALWAYS_ON)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", provider.get_tracer("test"))
    # FastAPI uses the global provider for its own spans, which must stay off.
    monkeypatch.setattr("opentelemetry.trace._TRACER_PROVIDER", provider)
    monkeypatch.setattr(telemetry.logger, "propagate", True)
    image = photo()
    with caplog.at_level("INFO"):
        live.post(
            "/v1/search",
            json={"text": f"7 {SECRET}", "image_base64": image},
            headers={"traceparent": f"00-{'a' * 32}-{'b' * 16}-00"},
        )
        live.service.encoder.failure = RuntimeError(SECRET)
        live.post("/v1/search", json={"text": f"7 {SECRET}"})
    spans = exporter.get_finished_spans()
    good, bad = (span for span in spans if span.name == "search")
    children = [span for span in spans if span.name != "search"]
    assert good.attributes["index_version"] == live.version
    assert good.attributes["model_version"] == MODEL_VERSION
    stages = {"encoder_wait", "text_inference", "vector_search", "rank", "metadata"}
    assert {f"stage.{name}.ms" for name in stages} <= set(good.attributes)
    assert bad.attributes["outcome"] == "internal_error:RuntimeError"
    assert not bad.status.is_ok
    # The caller's trace continues, and every stage is an interval inside its request.
    assert good.context.trace_id == int("a" * 32, 16)
    assert "a" * 32 in caplog.text
    assert {span.name for span in children} == stages - {"encoder_wait"}
    for child in children:
        assert child.parent.span_id == good.context.span_id
        assert good.start_time <= child.start_time <= child.end_time <= good.end_time
    exported = "".join(span.to_json() for span in spans) + caplog.text
    assert live.version in caplog.text
    assert SECRET not in exported
    assert image[:40] not in exported


def test_openapi_documents_examples_and_errors(stack):
    schema = stack.get("/openapi.json").json()
    examples = schema["components"]["schemas"]["SearchRequest"]["examples"]
    assert [set(example) - {"top_k"} for example in examples] == [
        {"text"},
        {"image_base64"},
        {"text", "image_base64"},
    ]
    assert {"200", "413", "422", "503"} <= set(schema["paths"]["/v1/search"]["post"]["responses"])


def test_demo_page_has_a_strict_policy_and_serves_only_its_folder(stack):
    page = stack.get("/")
    assert page.status_code == 200
    assert "script-src 'self'" in page.headers["Content-Security-Policy"]
    assert stack.get("/static/app.js").status_code == 200
    assert stack.get("/static/%2e%2e/config.py").status_code == 404
    assert stack.get("/images/00/00000000.jpg").status_code == 404
