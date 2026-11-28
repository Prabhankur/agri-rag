from __future__ import annotations

import json
import uuid
from dataclasses import asdict

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status

from app.api.v1.dependencies import get_container, require
from app.core.exceptions import NotFoundError, ValidationFailedError
from app.core.security import Principal
from app.database.repositories import IngestionJobRepository
from app.domain.enums import Role
from app.schemas.common import Page, PageParams
from app.schemas.ingestion import (
    IndexRebuildResponse,
    IngestionAccepted,
    IngestionEventOut,
    IngestionHints,
    IngestionJobOut,
    IngestionRequest,
)
from app.services.container import Container

router = APIRouter(prefix="/ingestion", tags=["ingestion"])


def _job_out(job, events=None) -> IngestionJobOut:  # type: ignore[no-untyped-def]
    return IngestionJobOut(
        job_id=job.id, source=job.source_code, connector=job.connector, status=job.status,
        stats=job.stats or {}, error=job.error, created_at=job.created_at,
        started_at=job.started_at, finished_at=job.finished_at,
        events=[
            IngestionEventOut(source_uri=e.source_uri, outcome=e.outcome, document_id=e.document_id,
                              message=e.message, created_at=e.created_at)
            for e in events
        ] if events is not None else None,
    )


@router.post("", response_model=IngestionAccepted, status_code=status.HTTP_202_ACCEPTED,
             summary="Ingest files from the data directory or an allow-listed URL list")
async def trigger_ingestion(
    body: IngestionRequest,
    principal: Principal = Depends(require(Role.INGESTOR)),
    container: Container = Depends(get_container),
) -> IngestionAccepted:
    params = {
        "paths": body.paths,
        "urls": [str(u) for u in body.urls],
        "hints": body.hints.model_dump(mode="json", exclude_none=True) if body.hints else {},
    }
    svc = container.ingestion_service
    job_id = await svc.create_job(
        source_code=body.source, connector=body.connector, params=params, requested_by=principal.key_id
    )
    svc.start_in_background(job_id)
    return IngestionAccepted(job_id=job_id, status="queued",
                             status_url=f"{container.settings.app.api_prefix}/ingestion/status?job_id={job_id}")


@router.post("/upload", response_model=IngestionAccepted, status_code=status.HTTP_202_ACCEPTED,
             summary="Upload documents (PDF/HTML/CSV/XLSX/TXT/MD) for ingestion")
async def upload_documents(
    source: str = Form(..., pattern=r"^[a-z0-9_\-]{2,64}$"),
    files: list[UploadFile] = File(...),
    hints: str | None = Form(None, description="JSON-encoded IngestionHints"),
    principal: Principal = Depends(require(Role.INGESTOR)),
    container: Container = Depends(get_container),
) -> IngestionAccepted:
    try:
        parsed_hints = IngestionHints.model_validate_json(hints) if hints else None
    except ValueError as exc:
        raise ValidationFailedError(f"Invalid hints JSON: {exc}") from exc
    max_bytes = container.settings.ingestion.max_file_mb * 1024 * 1024
    payload: list[tuple[str, bytes]] = []
    for f in files:
        content = await f.read(max_bytes + 1)
        if len(content) > max_bytes:
            raise ValidationFailedError(f"{f.filename} exceeds the size limit")
        payload.append((f.filename or "upload", content))
    svc = container.ingestion_service
    upload_key = uuid.uuid4().hex
    paths = await svc.save_uploads(upload_key, payload)
    job_id = await svc.create_job(
        source_code=source, connector="upload",
        params={"paths": paths, "hints": json.loads(parsed_hints.model_dump_json(exclude_none=True)) if parsed_hints else {}},
        requested_by=principal.key_id,
    )
    svc.start_in_background(job_id)
    return IngestionAccepted(job_id=job_id, status="queued",
                             status_url=f"{container.settings.app.api_prefix}/ingestion/status?job_id={job_id}")


@router.get("/status", response_model=IngestionJobOut | Page[IngestionJobOut],
            summary="Status of one job (job_id) or a paginated list of recent jobs")
async def ingestion_status(
    job_id: uuid.UUID | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    _: Principal = Depends(require(Role.INGESTOR)),
    container: Container = Depends(get_container),
) -> IngestionJobOut | Page[IngestionJobOut]:
    async with container.db.session() as s:
        repo = IngestionJobRepository(s)
        if job_id:
            job = await repo.get(job_id)
            if job is None:
                raise NotFoundError(f"Job {job_id} not found")
            return _job_out(job, await repo.events(job_id))
        pp = PageParams(page=page, page_size=page_size)
        jobs, total = await repo.list(offset=pp.offset, limit=pp.page_size)
        return Page[IngestionJobOut](items=[_job_out(j) for j in jobs], total=total, page=page, page_size=page_size)


@router.post("/index/rebuild", response_model=IndexRebuildResponse, summary="Force a full index rebuild (admin)")
async def rebuild_index(
    _: Principal = Depends(require(Role.ADMIN)),
    container: Container = Depends(get_container),
) -> IndexRebuildResponse:
    await container.embedding_service.embed_pending()
    r = await container.index_manager.build(full=True, reason="admin request")
    return IndexRebuildResponse(**asdict(r))
