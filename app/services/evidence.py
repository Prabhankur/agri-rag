"""Hydrates retrieval candidates into citeable evidence from Postgres (source of truth).

Re-checking ``is_active`` here means a chunk deactivated after the index was built (document
superseded) is never shown, even before the next index rebuild.
"""

from __future__ import annotations

from app.database.repositories import ChunkRepository
from app.database.session import Database
from app.domain.models import Candidate, EvidenceChunk


class EvidenceLoader:
    def __init__(self, db: Database) -> None:
        self.db = db

    async def load(self, candidates: list[Candidate]) -> list[EvidenceChunk]:
        if not candidates:
            return []
        async with self.db.session() as s:
            repo = ChunkRepository(s)
            chunks = await repo.get_many([c.chunk_id for c in candidates])
            parent_ids = sorted({c.parent_id for c in chunks if c.parent_id is not None})
            parents = {p.id: p for p in await repo.get_many(parent_ids, active_only=False)}
        by_id = {c.id: c for c in chunks}
        out: list[EvidenceChunk] = []
        for cand in candidates:
            ch = by_id.get(cand.chunk_id)
            if ch is None:
                continue
            doc = ch.document
            parent = parents.get(ch.parent_id) if ch.parent_id else None
            out.append(
                EvidenceChunk(
                    chunk_id=ch.id,
                    document_id=doc.id,
                    text=ch.text,
                    parent_text=parent.text if parent else None,
                    heading_path=list(ch.heading_path or []),
                    page_start=ch.page_start,
                    page_end=ch.page_end,
                    source_type=doc.source.source_type,
                    document_type=doc.document_type,
                    title=doc.title,
                    source_uri=doc.source_uri,
                    publisher=doc.publisher,
                    publication_date=doc.publication_date,
                    states=list(ch.states or []),
                    seasons=list(ch.seasons or []),
                    crops=list(ch.crops or []),
                    score=cand.fused_score,
                    flags=list(ch.flags or []),
                    parent_id=ch.parent_id,
                    fused_score=cand.fused_score,
                )
            )
        return out
