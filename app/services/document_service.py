from __future__ import annotations

from app.core.exceptions import NotFoundError
from app.database.models import Chunk, Document
from app.database.repositories import ChunkRepository, DocumentListFilter, DocumentRepository
from app.database.session import Database
from app.schemas.document import ChunkOut, DocumentOut


def to_document_out(d: Document) -> DocumentOut:
    return DocumentOut(
        id=d.id, source=d.source.code, source_type=d.source.source_type, source_uri=d.source_uri,
        title=d.title, document_type=d.document_type, language=d.language, publisher=d.publisher,
        publication_date=d.publication_date, states=d.states, seasons=d.seasons, crops=d.crops,
        entities=d.entities, version=d.version, is_current=d.is_current, status=d.status,
        page_count=d.page_count, content_hash=d.content_hash, metadata=d.extra_metadata,
        created_at=d.created_at, updated_at=d.updated_at,
    )


def to_chunk_out(c: Chunk) -> ChunkOut:
    return ChunkOut(
        id=c.id, kind=c.kind, ordinal=c.ordinal, parent_id=c.parent_id, text=c.text,
        token_count=c.token_count, heading_path=c.heading_path, page_start=c.page_start,
        page_end=c.page_end, crops=c.crops, states=c.states, seasons=c.seasons,
        is_recommendation_block=c.is_recommendation_block, contains_table=c.contains_table,
        is_active=c.is_active, embedding_status=c.embedding_status, flags=c.flags,
    )


class DocumentService:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def get(self, document_id: int) -> DocumentOut:
        async with self.db.session() as s:
            doc = await DocumentRepository(s).get(document_id)
            if doc is None:
                raise NotFoundError(f"Document {document_id} not found")
            return to_document_out(doc)

    async def list_documents(self, flt: DocumentListFilter, *, offset: int, limit: int) -> tuple[list[DocumentOut], int]:
        async with self.db.session() as s:
            docs, total = await DocumentRepository(s).list(flt, offset=offset, limit=limit)
            return [to_document_out(d) for d in docs], total

    async def chunks(self, document_id: int, *, offset: int, limit: int) -> tuple[list[ChunkOut], int]:
        async with self.db.session() as s:
            if await DocumentRepository(s).get(document_id) is None:
                raise NotFoundError(f"Document {document_id} not found")
            rows, total = await ChunkRepository(s).list_for_document(document_id, offset=offset, limit=limit)
            return [to_chunk_out(c) for c in rows], total
