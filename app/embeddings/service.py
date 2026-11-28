"""Embeds pending chunks and persists vectors in Postgres (the source of truth for rebuilds)."""

from __future__ import annotations

import asyncio

from app.core.logging import get_logger
from app.core.observability import EMBEDDED_CHUNKS
from app.database.repositories import ChunkRepository, EmbeddingRepository
from app.database.session import Database
from app.domain.enums import EmbeddingStatus
from app.embeddings.base import EmbeddingProvider
from app.ingestion.chunkers.base import build_index_text

log = get_logger(__name__)


class EmbeddingService:
    def __init__(self, db: Database, provider: EmbeddingProvider, batch_size: int = 64) -> None:
        self.db = db
        self.provider = provider
        self.batch_size = batch_size

    async def embed_pending(self, *, max_chunks: int | None = None, retry_failed: bool = True) -> dict[str, int]:
        """Embed pending chunks. Previously failed chunks are retried once per call."""
        if retry_failed:
            async with self.db.session() as s:
                await ChunkRepository(s).reset_failed_embeddings()
        embedded = failed = 0
        after_id = 0
        while max_chunks is None or embedded + failed < max_chunks:
            async with self.db.session() as s:
                rows = await ChunkRepository(s).pending_embedding(
                    limit=self.batch_size, after_id=after_id
                )
            if not rows:
                break
            after_id = rows[-1]["id"]
            ids = [r["id"] for r in rows]
            texts = [build_index_text(r["title"], r["heading_path"], r["text"]) for r in rows]
            try:
                vectors = await asyncio.to_thread(self.provider.embed_documents, texts)
            except Exception as exc:
                log.exception("embedding_batch_failed", first_id=ids[0], error=str(exc))
                async with self.db.session() as s:
                    await ChunkRepository(s).set_embedding_status(ids, EmbeddingStatus.FAILED)
                failed += len(ids)
                continue
            async with self.db.session() as s:  # vectors + status in one transaction
                await EmbeddingRepository(s).upsert_many(
                    self.provider.model_name, list(zip(ids, vectors, strict=True))
                )
                await ChunkRepository(s).set_embedding_status(ids, EmbeddingStatus.EMBEDDED)
            embedded += len(ids)
            EMBEDDED_CHUNKS.inc(len(ids))
        log.info("embedding_complete", embedded=embedded, failed=failed)
        return {"embedded": embedded, "failed": failed}
