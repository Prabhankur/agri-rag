from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import __version__
from app.api.v1.dependencies import get_container, get_principal
from app.core.observability import REGISTRY
from app.core.security import require_role
from app.database.repositories import ChunkRepository, DocumentRepository
from app.domain.enums import Role
from app.schemas.document import HealthResponse
from app.services.container import Container

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness and readiness")
async def health(response: Response, container: Container = Depends(get_container)) -> HealthResponse:
    db_ok = await container.db.ping()
    bundle = container.index_manager.bundle
    checks = {
        "database": "ok" if db_ok else "unavailable",
        "index": {"loaded": bundle is not None, "version": bundle.version if bundle else None,
                  "vectors": bundle.dense.ntotal if bundle else 0},
        "llm_providers": len(container.router.providers),
    }
    if not db_ok:
        status = "unhealthy"
        response.status_code = 503
    elif bundle is None or not container.router.providers:
        status = "degraded"  # serving possible only partially (no index → 503 on query; no LLM → sources only)
    else:
        status = "ok"
    return HealthResponse(status=status, version=__version__, environment=container.settings.app.env, checks=checks)


@router.get("/metrics", summary="Prometheus metrics", response_class=Response)
async def metrics(request: Request, container: Container = Depends(get_container)) -> Response:
    if container.settings.security.metrics_require_auth:
        principal = await get_principal(request, container)
        require_role(principal, Role.ADMIN)
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@router.get("/metrics/summary", summary="Operational summary: index, corpus, LLM budget and routing (admin)")
async def metrics_summary(request: Request, container: Container = Depends(get_container)) -> dict:
    principal = await get_principal(request, container)
    require_role(principal, Role.ADMIN)
    async with container.db.session() as s:
        docs = await DocumentRepository(s).count_by_status()
        chunks = await ChunkRepository(s).count_active()
    bundle = container.index_manager.bundle
    return {
        "index": bundle.manifest if bundle else None,
        "documents_by_status": docs,
        "active_child_chunks_by_embedding_status": chunks,
        "llm_budget": container.token_manager.snapshot(),
        "llm_providers": container.router.status(),
    }
