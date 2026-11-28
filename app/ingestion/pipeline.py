"""Ingestion pipeline: fetch → validate → dedup → parse → quality gate → enrich → chunk → persist.

Each document is processed in its own transaction, so one corrupt PDF never rolls back a batch.
Re-running a job is idempotent: unchanged files are detected by content hash and skipped,
changed files at the same URI become a new *version* that supersedes the old one (old chunks
are deactivated, not deleted, preserving the audit trail of what was cited when).
"""

from __future__ import annotations

import asyncio
import uuid
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePosixPath

from app.core.config import Settings
from app.core.exceptions import AgriRAGError
from app.core.logging import get_logger
from app.database.models import Document, Source
from app.database.repositories import (
    ChunkRepository,
    DocumentRepository,
    IngestionJobRepository,
    SourceRepository,
)
from app.database.session import Database
from app.domain.enums import DocumentStatus
from app.domain.models import RawDocument
from app.ingestion.chunkers.base import Chunker
from app.ingestion.cleaners.dedup import (
    find_near_duplicate,
    sha256_bytes,
    simhash64,
    text_fingerprint,
    to_signed64,
)
from app.ingestion.cleaners.normalizer import TextNormalizer
from app.ingestion.cleaners.quality import DocumentQualityChecker
from app.ingestion.connectors.base import FetchFailure, SourceConnector
from app.ingestion.enrichment.enricher import MetadataEnricher
from app.ingestion.parsers.base import ParserRegistry
from app.ingestion.parsers.html import HtmlParser
from app.ingestion.parsers.pdf import PdfParser
from app.ingestion.parsers.tabular import HeaderMapper, TabularParser
from app.ingestion.parsers.text import PlainTextParser
from app.ingestion.sources import SourceProfile, SourceProfileRegistry
from app.ingestion.storage import RawDocumentStore
from app.ingestion.validation import validate_file

log = get_logger(__name__)


class Outcome(StrEnum):
    INGESTED = "ingested"
    NEW_VERSION = "new_version"
    UNCHANGED = "unchanged"
    DUPLICATE = "duplicate"
    NEAR_DUPLICATE = "near_duplicate"
    FAILED = "failed"


@dataclass(slots=True)
class IngestionStats:
    outcomes: Counter[str] = field(default_factory=Counter)
    chunks_created: int = 0
    chunks_deactivated: int = 0
    warnings: int = 0

    def to_dict(self) -> dict:
        return {
            "outcomes": {str(k): v for k, v in self.outcomes.items()},
            "documents_seen": sum(self.outcomes.values()),
            "chunks_created": self.chunks_created,
            "chunks_deactivated": self.chunks_deactivated,
            "warnings": self.warnings,
        }


def build_parser_registry(
    normalizer: TextNormalizer, settings: Settings, header_mapper: HeaderMapper | None = None
) -> ParserRegistry:
    return ParserRegistry(
        [
            PdfParser(normalizer, max_pages=settings.ingestion.max_pdf_pages),
            HtmlParser(normalizer),
            TabularParser(normalizer, header_mapper=header_mapper),
            PlainTextParser(normalizer),
        ]
    )


class IngestionPipeline:
    def __init__(
        self,
        *,
        db: Database,
        settings: Settings,
        normalizer: TextNormalizer,
        quality: DocumentQualityChecker,
        enricher: MetadataEnricher,
        chunker: Chunker,
        store: RawDocumentStore,
        profiles: SourceProfileRegistry,
        parser_factory: Callable[[SourceProfile], ParserRegistry] | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.normalizer = normalizer
        self.quality = quality
        self.enricher = enricher
        self.chunker = chunker
        self.store = store
        self.profiles = profiles
        self.parser_factory = parser_factory or (
            lambda profile: build_parser_registry(normalizer, settings, profile.header_mapper())
        )

    async def run(self, job_id: uuid.UUID, source_code: str, connector: SourceConnector) -> IngestionStats:
        async with self.db.session() as s:
            source = await SourceRepository(s).get_by_code(source_code)
        if source is None or not source.is_active:
            raise AgriRAGError(f"Unknown or inactive source '{source_code}'")
        profile = self.profiles.get(source.code, source.source_type)
        parsers = self.parser_factory(profile)
        stats = IngestionStats()

        async for item in connector.fetch():
            if isinstance(item, FetchFailure):
                stats.outcomes[Outcome.FAILED] += 1
                await self._event(job_id, item.source_uri, Outcome.FAILED, None, item.error)
                continue
            item.hints = {**profile.default_hints(), **item.hints}
            try:
                outcome, doc_id, message, created, deactivated, warns = await self._process(
                    job_id, source, profile, parsers, item
                )
            except AgriRAGError as exc:
                outcome, doc_id, message, created, deactivated, warns = (
                    Outcome.FAILED, None, f"{exc.code}: {exc.message}", 0, 0, 0
                )
            except Exception as exc:  # defensive: never let one document kill the job
                log.exception("ingestion_unexpected_error", uri=item.source_uri)
                outcome, doc_id, message, created, deactivated, warns = (
                    Outcome.FAILED, None, f"unexpected error: {type(exc).__name__}", 0, 0, 0
                )
            stats.outcomes[outcome] += 1
            stats.chunks_created += created
            stats.chunks_deactivated += deactivated
            stats.warnings += warns
            await self._event(job_id, item.source_uri, outcome, doc_id, message)
            log.info("document_processed", uri=item.source_uri, outcome=outcome, document_id=doc_id)
        return stats

    async def _event(self, job_id, uri, outcome, doc_id, message) -> None:  # type: ignore[no-untyped-def]
        async with self.db.session() as s:
            await IngestionJobRepository(s).add_event(
                job_id, source_uri=uri, outcome=str(outcome), document_id=doc_id, message=message
            )

    async def _process(
        self,
        job_id: uuid.UUID,
        source: Source,
        profile: SourceProfile,
        parsers: ParserRegistry,
        raw: RawDocument,
    ) -> tuple[Outcome, int | None, str | None, int, int, int]:
        ext = validate_file(
            raw.filename,
            raw.content,
            allowed_extensions=self.settings.ingestion.allowed_extensions,
            max_bytes=self.settings.ingestion.max_file_mb * 1024 * 1024,
        )
        content_hash = sha256_bytes(raw.content)

        async with self.db.session() as s:
            docs = DocumentRepository(s)
            existing = await docs.get_current_by_uri(raw.source_uri)
            if existing and existing.content_hash == content_hash and existing.status == DocumentStatus.PROCESSED:
                return Outcome.UNCHANGED, existing.id, None, 0, 0, 0
            dup = await docs.find_processed_by_hash(content_hash=content_hash)
            if dup and dup.source_uri != raw.source_uri:
                return Outcome.DUPLICATE, dup.id, f"identical bytes to document {dup.id}", 0, 0, 0

        # CPU-bound work off the event loop.
        parser = parsers.for_document(raw)
        parsed = await asyncio.to_thread(parser.parse, raw)
        report = self.quality.check(parsed)
        if not report.passed:
            return Outcome.FAILED, None, "quality: " + "; ".join(report.errors), 0, 0, 0

        full_text = parsed.full_text
        text_hash = text_fingerprint(full_text)
        simhash = to_signed64(simhash64(full_text))

        async with self.db.session() as s:
            docs = DocumentRepository(s)
            dup = await docs.find_processed_by_hash(text_hash=text_hash)
            if dup and dup.source_uri != raw.source_uri:
                return Outcome.DUPLICATE, dup.id, f"identical text to document {dup.id}", 0, 0, 0
            candidates = [
                c for c in await docs.simhash_candidates(source.id)
                if not existing or c[0] != existing.id
            ]
        near = find_near_duplicate(simhash, candidates, self.settings.ingestion.near_duplicate_hamming)
        if near is not None:
            return Outcome.NEAR_DUPLICATE, near, f"near-duplicate of document {near}", 0, 0, 0

        profile_data = self.enricher.enrich(raw, parsed)
        profile_data, extra_meta, warnings = profile.refine(raw, parsed, profile_data)
        warnings = report.warnings + warnings
        drafts = await asyncio.to_thread(self.chunker.chunk, parsed)
        if not any(d.kind.value == "child" for d in drafts):
            return Outcome.FAILED, None, "chunker produced no retrievable chunks", 0, 0, 0
        stored = await asyncio.to_thread(self.store.put, content_hash, raw.content, ext)

        async with self.db.session() as s:
            docs = DocumentRepository(s)
            chunks = ChunkRepository(s)
            existing = await docs.get_current_by_uri(raw.source_uri)  # re-read inside the txn
            version = (existing.version + 1) if existing else 1
            if existing:
                existing.is_current = False
                await s.flush()
            doc = Document(
                source_id=source.id,
                source_uri=raw.source_uri,
                filename=PurePosixPath(raw.filename).name,
                stored_path=str(stored),
                title=(raw.hints.get("title") or parsed.title or raw.filename)[:1000],
                document_type=profile_data.document_type.value,
                mime_type=raw.mime_type,
                language=profile_data.language,
                publisher=raw.hints.get("publisher"),
                publication_date=profile_data.publication_date,
                states=sorted(profile_data.states),
                seasons=sorted(profile_data.seasons),
                crops=sorted(profile_data.entities.crops),
                entities=profile_data.entities.to_dict(),
                extra_metadata={
                    **extra_meta,
                    "quality": report.metrics,
                    "warnings": warnings,
                    "hints": {k: v for k, v in raw.hints.items() if k != "publisher"},
                    "parser": type(parser).__name__,
                    "fetched_at": raw.fetched_at.isoformat() if raw.fetched_at else None,
                },
                content_hash=content_hash,
                text_hash=text_hash,
                simhash=simhash,
                page_count=parsed.page_count,
                version=version,
                is_current=True,
                status=DocumentStatus.PROCESSED.value,
                ingestion_job_id=job_id,
            )
            await docs.add(doc)
            deactivated = await docs.supersede(existing, doc.id) if existing else 0
            created = await chunks.add_drafts(
                doc.id,
                drafts,
                doc_states=doc.states,
                doc_seasons=doc.seasons,
                doc_crops=doc.crops,
            )
            outcome = Outcome.NEW_VERSION if existing else Outcome.INGESTED
            msg = "; ".join(warnings) if warnings else None
            return outcome, doc.id, msg, len(created), deactivated, len(warnings)
