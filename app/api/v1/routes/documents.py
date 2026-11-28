from __future__ import annotations

from fastapi import APIRouter, Depends, Path, Query

from app.api.v1.dependencies import get_container, require
from app.core.security import Principal
from app.database.repositories import DocumentListFilter
from app.domain.enums import Role
from app.schemas.common import Page, PageParams
from app.schemas.document import ChunkOut, DocumentOut
from app.services.container import Container
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=Page[DocumentOut], summary="List documents (paginated)")
async def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    source_type: str | None = Query(None, max_length=32),
    document_type: str | None = Query(None, max_length=64),
    crop: str | None = Query(None, max_length=80),
    state: str | None = Query(None, max_length=80),
    include_superseded: bool = False,
    _: Principal = Depends(require(Role.READER)),
    container: Container = Depends(get_container),
) -> Page[DocumentOut]:
    pp = PageParams(page=page, page_size=page_size)
    flt = DocumentListFilter(
        source_type=source_type, document_type=document_type,
        crop=crop.lower() if crop else None, state=state.lower() if state else None,
        current_only=not include_superseded,
    )
    items, total = await DocumentService(container.db).list_documents(flt, offset=pp.offset, limit=pp.page_size)
    return Page[DocumentOut](items=items, total=total, page=page, page_size=page_size)


@router.get("/{document_id}", response_model=DocumentOut, summary="Document metadata and provenance")
async def get_document(
    document_id: int = Path(..., ge=1),
    _: Principal = Depends(require(Role.READER)),
    container: Container = Depends(get_container),
) -> DocumentOut:
    return await DocumentService(container.db).get(document_id)


@router.get("/{document_id}/chunks", response_model=Page[ChunkOut], summary="Chunks of a document (paginated)")
async def get_document_chunks(
    document_id: int = Path(..., ge=1),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    _: Principal = Depends(require(Role.READER)),
    container: Container = Depends(get_container),
) -> Page[ChunkOut]:
    pp = PageParams(page=page, page_size=page_size)
    items, total = await DocumentService(container.db).chunks(document_id, offset=pp.offset, limit=pp.page_size)
    return Page[ChunkOut](items=items, total=total, page=page, page_size=page_size)
