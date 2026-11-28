"""Repositories for sources, documents, chunks and embeddings.

Repositories encapsulate SQL; they never commit (the caller's unit of work does), which keeps
multi-step operations such as "supersede old version + insert new chunks" atomic.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import Select, and_, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import noload

from app.database.models import Chunk, ChunkEmbedding, Document, Source
from app.domain.enums import ChunkKind, DocumentStatus, EmbeddingStatus
from app.domain.models import ChunkDraft


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class SourceRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_code(self, code: str) -> Source | None:
        return await self.session.scalar(select(Source).where(Source.code == code))

    async def upsert(
        self,
        *,
        code: str,
        name: str,
        source_type: str,
        reliability: float,
        base_url: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> Source:
        stmt = (
            pg_insert(Source)
            .values(
                code=code,
                name=name,
                source_type=source_type,
                reliability=reliability,
                base_url=base_url,
                config=config or {},
            )
            .on_conflict_do_update(
                index_elements=[Source.code],
                set_={"name": name, "reliability": reliability, "base_url": base_url},
            )
            .returning(Source.id)
        )
        source_id = await self.session.scalar(stmt)
        source = await self.session.get(Source, source_id, populate_existing=True)
        assert source is not None
        return source

    async def list(self) -> Sequence[Source]:
        return (await self.session.scalars(select(Source).order_by(Source.code))).all()


@dataclass(slots=True)
class DocumentListFilter:
    source_type: str | None = None
    document_type: str | None = None
    crop: str | None = None
    state: str | None = None
    status: str | None = None
    current_only: bool = True


class DocumentRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, document_id: int) -> Document | None:
        return await self.session.get(Document, document_id)

    async def get_current_by_uri(self, source_uri: str) -> Document | None:
        return await self.session.scalar(
            select(Document).where(Document.source_uri == source_uri, Document.is_current)
        )

    async def find_processed_by_hash(
        self, *, content_hash: str | None = None, text_hash: str | None = None
    ) -> Document | None:
        conds = [Document.status == DocumentStatus.PROCESSED, Document.is_current]
        if content_hash:
            conds.append(Document.content_hash == content_hash)
        elif text_hash:
            conds.append(Document.text_hash == text_hash)
        else:
            return None
        return await self.session.scalar(select(Document).where(*conds).limit(1))

    async def simhash_candidates(self, source_id: int, limit: int = 50_000) -> list[tuple[int, int]]:
        rows = await self.session.execute(
            select(Document.id, Document.simhash)
            .where(
                Document.source_id == source_id,
                Document.is_current,
                Document.status == DocumentStatus.PROCESSED,
                Document.simhash.is_not(None),
            )
            .limit(limit)
        )
        return [(r[0], r[1]) for r in rows.all()]

    async def add(self, document: Document) -> Document:
        self.session.add(document)
        await self.session.flush()
        return document

    async def supersede(self, old: Document, new_id: int) -> int:
        """Mark ``old`` non-current and deactivate its chunks. Returns deactivated chunk count."""
        old.is_current = False
        old.status = DocumentStatus.SUPERSEDED
        old.superseded_by_id = new_id
        result = await self.session.execute(
            update(Chunk)
            .where(Chunk.document_id == old.id, Chunk.is_active)
            .values(is_active=False)
        )
        await self.session.flush()
        return result.rowcount or 0

    def _apply_filter(self, stmt: Select[Any], flt: DocumentListFilter) -> Select[Any]:
        if flt.current_only:
            stmt = stmt.where(Document.is_current)
        if flt.source_type:
            stmt = stmt.join(Source).where(Source.source_type == flt.source_type)
        if flt.document_type:
            stmt = stmt.where(Document.document_type == flt.document_type)
        if flt.crop:
            stmt = stmt.where(Document.crops.any(flt.crop))
        if flt.state:
            stmt = stmt.where(Document.states.any(flt.state))
        if flt.status:
            stmt = stmt.where(Document.status == flt.status)
        return stmt

    async def list(
        self, flt: DocumentListFilter, *, offset: int, limit: int
    ) -> tuple[Sequence[Document], int]:
        base = self._apply_filter(select(Document), flt)
        total = await self.session.scalar(
            self._apply_filter(select(func.count(Document.id)), flt)
        )
        items = (
            await self.session.scalars(base.order_by(Document.id.desc()).offset(offset).limit(limit))
        ).unique().all()
        return items, int(total or 0)

    async def count_by_status(self) -> dict[str, int]:
        rows = await self.session.execute(
            select(Document.status, func.count()).group_by(Document.status)
        )
        return {r[0]: int(r[1]) for r in rows.all()}


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add_drafts(
        self,
        document_id: int,
        drafts: Sequence[ChunkDraft],
        *,
        doc_states: Sequence[str],
        doc_seasons: Sequence[str],
        doc_crops: Sequence[str],
    ) -> list[Chunk]:
        """Insert parents first (to obtain ids), then children linked to their parent.

        Child chunks inherit document-level geography/season/crop when they have none of their
        own, so that metadata filters work on chunks from region-specific advisories.
        """
        parents: dict[int, Chunk] = {}
        created: list[Chunk] = []
        for d in (d for d in drafts if d.kind == ChunkKind.PARENT):
            row = self._to_row(document_id, d, None, doc_states, doc_seasons, doc_crops)
            self.session.add(row)
            parents[d.ordinal] = row
            created.append(row)
        await self.session.flush()
        for d in (d for d in drafts if d.kind == ChunkKind.CHILD):
            parent = parents.get(d.parent_ordinal) if d.parent_ordinal is not None else None
            row = self._to_row(
                document_id, d, parent.id if parent else None, doc_states, doc_seasons, doc_crops
            )
            self.session.add(row)
            created.append(row)
        await self.session.flush()
        return created

    @staticmethod
    def _to_row(
        document_id: int,
        d: ChunkDraft,
        parent_id: int | None,
        doc_states: Sequence[str],
        doc_seasons: Sequence[str],
        doc_crops: Sequence[str],
    ) -> Chunk:
        ents = d.entities
        return Chunk(
            document_id=document_id,
            parent_id=parent_id,
            kind=d.kind.value,
            ordinal=d.ordinal,
            text=d.text,
            text_hash=sha256_text(d.text),
            token_count=d.token_count,
            heading_path=list(d.heading_path),
            page_start=d.page_start,
            page_end=d.page_end,
            entities=ents.to_dict(),
            crops=sorted(ents.crops) or list(doc_crops),
            states=sorted(ents.locations) or list(doc_states),
            seasons=sorted(ents.seasons) or list(doc_seasons),
            is_recommendation_block=d.is_recommendation_block,
            contains_table=d.contains_table,
            flags=list(d.flags),
            is_active=True,
            embedding_status=(
                EmbeddingStatus.PENDING if d.kind == ChunkKind.CHILD else EmbeddingStatus.EMBEDDED
            ),
        )

    async def get_many(self, ids: Sequence[int], *, active_only: bool = True) -> list[Chunk]:
        if not ids:
            return []
        stmt = select(Chunk).where(Chunk.id.in_(list(ids)))
        if active_only:
            stmt = stmt.where(Chunk.is_active)
        rows = (await self.session.scalars(stmt)).unique().all()
        by_id = {c.id: c for c in rows}
        return [by_id[i] for i in ids if i in by_id]

    async def list_for_document(
        self, document_id: int, *, offset: int, limit: int
    ) -> tuple[Sequence[Chunk], int]:
        total = await self.session.scalar(
            select(func.count(Chunk.id)).where(Chunk.document_id == document_id)
        )
        rows = (
            await self.session.scalars(
                select(Chunk)
                .options(noload(Chunk.document))
                .where(Chunk.document_id == document_id)
                .order_by(Chunk.kind, Chunk.ordinal)
                .offset(offset)
                .limit(limit)
            )
        ).all()
        return rows, int(total or 0)

    async def pending_embedding(self, *, limit: int, after_id: int = 0) -> list[dict[str, Any]]:
        """Active child chunks awaiting embedding, with the fields needed for the index text."""
        rows = await self.session.execute(
            select(Chunk.id, Chunk.text, Chunk.heading_path, Document.title)
            .join(Document, Document.id == Chunk.document_id)
            .where(
                Chunk.is_active,
                Chunk.kind == ChunkKind.CHILD.value,
                Chunk.embedding_status == EmbeddingStatus.PENDING.value,
                Chunk.id > after_id,
            )
            .order_by(Chunk.id)
            .limit(limit)
        )
        return [dict(r._mapping) for r in rows.all()]

    async def reset_failed_embeddings(self) -> int:
        result = await self.session.execute(
            update(Chunk)
            .where(Chunk.is_active, Chunk.embedding_status == EmbeddingStatus.FAILED.value)
            .values(embedding_status=EmbeddingStatus.PENDING.value)
        )
        return result.rowcount or 0

    async def set_embedding_status(self, ids: Sequence[int], status: EmbeddingStatus) -> None:
        if ids:
            await self.session.execute(
                update(Chunk).where(Chunk.id.in_(list(ids))).values(embedding_status=status.value)
            )

    async def iter_index_rows(self, *, batch_size: int = 2000) -> AsyncIterator[list[dict[str, Any]]]:
        """Stream active, embedded child chunks with the metadata needed by the indexes."""
        last_id = 0
        while True:
            rows = await self.session.execute(
                select(
                    Chunk.id,
                    Chunk.document_id,
                    Chunk.parent_id,
                    Chunk.text,
                    Chunk.heading_path,
                    Chunk.crops,
                    Chunk.states,
                    Chunk.seasons,
                    Chunk.entities,
                    Document.title,
                    Document.document_type,
                    Document.publication_date,
                    Document.language,
                    Source.source_type,
                )
                .join(Document, Document.id == Chunk.document_id)
                .join(Source, Source.id == Document.source_id)
                .where(
                    Chunk.is_active,
                    Chunk.kind == ChunkKind.CHILD.value,
                    Chunk.embedding_status == EmbeddingStatus.EMBEDDED.value,
                    Chunk.id > last_id,
                )
                .order_by(Chunk.id)
                .limit(batch_size)
            )
            batch = [dict(r._mapping) for r in rows.all()]
            if not batch:
                return
            last_id = batch[-1]["id"]
            yield batch

    async def active_child_ids(self) -> set[int]:
        rows = await self.session.scalars(
            select(Chunk.id).where(Chunk.is_active, Chunk.kind == ChunkKind.CHILD.value)
        )
        return set(rows.all())

    async def count_active(self) -> dict[str, int]:
        rows = await self.session.execute(
            select(Chunk.embedding_status, func.count())
            .where(Chunk.is_active, Chunk.kind == ChunkKind.CHILD.value)
            .group_by(Chunk.embedding_status)
        )
        return {r[0]: int(r[1]) for r in rows.all()}


class EmbeddingRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_many(self, model_name: str, items: Sequence[tuple[int, np.ndarray]]) -> None:
        if not items:
            return
        values = [
            {
                "chunk_id": cid,
                "model_name": model_name,
                "dimension": int(vec.shape[0]),
                "vector": np.asarray(vec, dtype="<f4").tobytes(),
            }
            for cid, vec in items
        ]
        stmt = pg_insert(ChunkEmbedding).values(values)
        stmt = stmt.on_conflict_do_update(
            index_elements=[ChunkEmbedding.chunk_id, ChunkEmbedding.model_name],
            set_={"vector": stmt.excluded.vector, "dimension": stmt.excluded.dimension},
        )
        await self.session.execute(stmt)

    async def get_vectors(self, model_name: str, chunk_ids: Sequence[int]) -> dict[int, np.ndarray]:
        if not chunk_ids:
            return {}
        rows = await self.session.execute(
            select(ChunkEmbedding.chunk_id, ChunkEmbedding.vector, ChunkEmbedding.dimension).where(
                and_(
                    ChunkEmbedding.model_name == model_name,
                    ChunkEmbedding.chunk_id.in_(list(chunk_ids)),
                )
            )
        )
        return {
            r[0]: np.frombuffer(r[1], dtype="<f4").reshape(r[2]).copy() for r in rows.all()
        }
