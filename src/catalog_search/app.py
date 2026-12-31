"""HTTP API."""

import math
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from catalog_search.api_models import (
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
    Readiness,
    Result,
    ScoreComponents,
    SearchRequest,
    SearchResponse,
)
from catalog_search.config import Settings
from catalog_search.encoder_process import (
    EncoderBusyError,
    EncoderProcess,
    EncoderUnavailableError,
)
from catalog_search.engine import Hit
from catalog_search.images import InvalidImageError
from catalog_search.registry import Registry
from catalog_search.service import IndexUnavailableError, SearchService
from catalog_search.telemetry import configure, observe_search

MODEL_START_SECONDS = 110
WEB = Path(__file__).parent / "web"
PAGE_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; "
    "connect-src 'self'; img-src 'self' blob:; form-action 'none'; base-uri 'none'; "
    "frame-ancestors 'none'"
)

FAILURES: dict[type[Exception], tuple[int, ErrorCode]] = {
    InvalidImageError: (422, "invalid_image"),
    EncoderUnavailableError: (503, "model_unavailable"),
    EncoderBusyError: (503, "overloaded"),
    IndexUnavailableError: (503, "index_unavailable"),
}


def error(status: int, code: ErrorCode, message: str, request_id: str) -> JSONResponse:
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=request_id))
    headers = {"Retry-After": "5"} if status == 503 else None
    return JSONResponse(body.model_dump(), status, headers)


def create_app(settings: Settings, service: SearchService | None = None) -> FastAPI:
    stop_telemetry = configure(settings)
    # Base64 needs 4 bytes for 3; leave room for the text field and JSON syntax.
    max_body = math.ceil(settings.max_image_bytes * 4 / 3) + 4 * settings.max_text_chars + 1_000

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.service = service
            yield
            return
        if settings.database_url is None:
            raise RuntimeError("CATALOG_DATABASE_URL is required to serve")
        registry = Registry(settings.database_url.get_secret_value())
        encoder = EncoderProcess(settings.model_device, settings.max_batch, settings.model_threads)
        app.state.service = SearchService(settings, registry, encoder)
        app.state.service.start()
        # A cold instance takes no requests until the model is loaded.
        encoder.wait_ready(MODEL_START_SECONDS)
        yield
        app.state.service.stop()
        encoder.close()
        registry.close()
        # uvicorn ends the process with the signal it received, which skips atexit handlers.
        stop_telemetry()

    app = FastAPI(
        title="Catalog Search Lab",
        version="1.0.0",
        lifespan=lifespan,
        # FastAPI's own telemetry records query strings and error messages. Ours has a fixed list.
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    @app.middleware("http")
    async def limit_body(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid.uuid4().hex
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > max_body:
                response: Response = error(
                    413,
                    "payload_too_large",
                    f"The request body must be at most {max_body} bytes",
                    request.state.request_id,
                )
                break
        else:
            request._body = bytes(body)  # Starlette replays this cached body to the endpoint
            response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, failure: RequestValidationError) -> JSONResponse:
        # Pydantic's own report repeats the input, which must not be echoed or logged.
        first = failure.errors()[0]
        field = ".".join(str(part) for part in first["loc"][1:])
        message = f"{field}: {first['msg']}" if field else first["msg"]
        return error(422, "invalid_request", message, request.state.request_id)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, failure: HTTPException) -> JSONResponse:
        code: ErrorCode = "not_found" if failure.status_code == 404 else "invalid_request"
        return error(failure.status_code, code, str(failure.detail), request.state.request_id)

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(WEB / "index.html", headers={"Content-Security-Policy": PAGE_POLICY})

    app.mount("/static", StaticFiles(directory=WEB))
    if settings.images_dir is not None:
        app.mount("/images", StaticFiles(directory=settings.images_dir))

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", responses={503: {"model": Readiness}})
    def readyz(request: Request) -> JSONResponse:
        state: SearchService = request.app.state.service
        engine = state.engine
        ready = engine is not None and state.encoder.ready
        body = Readiness(
            ready=ready,
            model="ready" if state.encoder.ready else "loading",
            index_version=engine.version if engine else None,
            database="ok" if state.database_ok else "unavailable",
            refresh_error=state.refresh_error,
        )
        return JSONResponse(body.model_dump(), 200 if ready else 503)

    @app.get("/startupz", responses={503: {}})
    def startupz(request: Request) -> JSONResponse:
        started = request.app.state.service.admits_traffic
        return JSONResponse({"started": started}, 200 if started else 503)

    errors: dict[int | str, dict[str, Any]] = {
        status: {"model": ErrorResponse} for status in (413, 422, 500, 503)
    }

    @app.post("/v1/search", response_model=SearchResponse, responses=errors)
    def search(
        query: SearchRequest, request: Request, response: Response
    ) -> SearchResponse | JSONResponse:
        state: SearchService = request.app.state.service
        request_id: str = request.state.request_id
        image = query.image_base64 or None
        with observe_search(request_id, request.headers.get("traceparent")) as record:

            def fail(status: int, code: ErrorCode, message: str) -> JSONResponse:
                record.status, record.outcome = status, code
                return error(status, code, message, request_id)

            record.modality = (
                "fusion" if query.text and image else "text" if query.text else "image"
            )
            if query.text and len(query.text) > settings.max_text_chars:
                limit = settings.max_text_chars
                return fail(422, "invalid_request", f"text: at most {limit} characters")
            if image and len(image) > settings.max_image_bytes:
                limit = settings.max_image_bytes
                return fail(413, "payload_too_large", f"The image must be at most {limit} bytes")
            try:
                engine, hits = state.search(query.text, image, query.top_k, record)
            except tuple(FAILURES) as failure:
                return fail(*FAILURES[type(failure)], str(failure))
            except Exception as failure:
                # The type is enough to find the bug; the message could contain request data.
                record.outcome = f"internal_error:{type(failure).__name__}"
                return error(500, "internal_error", "The search failed", request_id)
            products = state.describe(engine.version, [h.product_id for h in hits], record)
            record.degraded = products is None
            record.status, record.outcome = 200, "ok"
            response.headers["Server-Timing"] = ", ".join(
                f"{name};dur={seconds * 1000:.2f}" for name, seconds in record.stages.items()
            )

            def result(hit: Hit) -> Result:
                row = (products or {}).get(hit.product_id, {})
                return Result(
                    product_id=hit.product_id,
                    score=hit.score,
                    components=ScoreComponents(
                        vector=hit.vector_score,
                        lexical=hit.lexical_score,
                        rerank=hit.rerank_score,
                    ),
                    title=row.get("title"),
                    product_type=row.get("product_type"),
                    image_path=row.get("image_path"),
                )

            return SearchResponse(
                request_id=request_id,
                model_version=engine.model_version,
                index_version=engine.version,
                results=[result(hit) for hit in hits],
                degraded=["product_metadata"] if products is None else [],
            )

    return app
