"""FastAPI application factory: middleware, exception handlers, lifespan."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.exceptions import AgriRAGError, RateLimitExceededError
from app.core.logging import configure_logging, get_logger, request_id_ctx
from app.core.observability import HTTP_LATENCY, HTTP_REQUESTS
from app.services.container import Container, build_container

log = get_logger(__name__)
_RID = re.compile(r"^[A-Za-z0-9\-_.]{8,64}$")


def _error(status: int, code: str, message: str, details: dict | None = None, headers: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "request_id": request_id_ctx.get(),
                           "details": details or {}}},
        headers=headers,
    )


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())
    configure_logging(settings.app.log_level, settings.app.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c = container or build_container(settings)
        app.state.container = c
        await c.startup(recover_index=False)
        # Index recovery may rebuild from Postgres; run it in the background so the API (and
        # /health) come up immediately. /query returns 503 index_not_ready until it finishes.
        recovery = asyncio.create_task(c.index_manager.initialize(), name="index-recovery")
        log.info("startup_complete", env=settings.app.env, version=__version__)
        try:
            yield
        finally:
            recovery.cancel()
            await asyncio.gather(recovery, return_exceptions=True)
            await c.shutdown()

    app = FastAPI(
        title="Agri-RAG: Indian Agricultural Advisory API",
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs" if settings.app.env != "production" else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.app.env != "production" else None,
    )
    if settings.app.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.app.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", settings.security.api_key_header, "X-Request-ID"],
        )

    max_body = settings.ingestion.max_file_mb * 1024 * 1024 * settings.security.max_upload_files + 1_000_000

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        incoming = request.headers.get("X-Request-ID", "")
        rid = incoming if _RID.match(incoming) else uuid.uuid4().hex
        token = request_id_ctx.set(rid)
        start = time.perf_counter()
        try:
            length = int(request.headers.get("content-length") or 0)
            if length > max_body:
                response = _error(413, "payload_too_large", "Request body too large")
            else:
                response = await call_next(request)
        finally:
            request_id_ctx.reset(token)
        route = request.scope.get("route")
        route_path = getattr(route, "path", "unmatched")
        elapsed = time.perf_counter() - start
        HTTP_REQUESTS.labels(request.method, route_path, str(response.status_code)).inc()
        HTTP_LATENCY.labels(request.method, route_path).observe(elapsed)
        response.headers["X-Request-ID"] = rid
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        if elapsed * 1000 > settings.observability.slow_request_ms:
            log.warning("slow_request", path=route_path, ms=round(elapsed * 1000))
        return response

    @app.exception_handler(RateLimitExceededError)
    async def _rate_limited(_: Request, exc: RateLimitExceededError) -> JSONResponse:
        return _error(429, exc.code, exc.message, headers={"Retry-After": str(int(exc.retry_after) + 1)})

    @app.exception_handler(AgriRAGError)
    async def _app_error(_: Request, exc: AgriRAGError) -> JSONResponse:
        if exc.http_status >= 500:
            log.error("request_failed", code=exc.code, error=exc.message)
        # Internal details of 5xx errors are logged, not returned.
        details = exc.details if exc.http_status < 500 else {}
        return _error(exc.http_status, exc.code, exc.message, details)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return _error(422, "validation_failed", "Request validation failed", {"errors": errors})

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_error", error_type=type(exc).__name__)
        return _error(500, "internal_error", "An internal error occurred")

    app.include_router(api_router, prefix=settings.app.api_prefix)
    return app


def get_app() -> FastAPI:  # uvicorn factory entry point: `uvicorn app.main:get_app --factory`
    return create_app()
