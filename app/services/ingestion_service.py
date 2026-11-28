"""Ingestion jobs: create → run in background → embed → incremental index build → report."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError, ValidationFailedError
from app.core.logging import get_logger
from app.core.observability import INGESTED_DOCS
from app.database.repositories import IngestionJobRepository, SourceRepository
from app.database.session import Database
from app.domain.enums import JobStatus, SourceType
from app.embeddings.service import EmbeddingService
from app.ingestion.connectors.base import SourceConnector
from app.ingestion.connectors.http import HttpUrlConnector
from app.ingestion.connectors.local import LocalFilesConnector
from app.ingestion.pipeline import IngestionPipeline, Outcome
from app.ingestion.validation import safe_filename, validate_file
from app.retrieval.index_manager import IndexManager

log = get_logger(__name__)


class IngestionService:
    def __init__(
        self,
        *,
        db: Database,
        settings: Settings,
        pipeline: IngestionPipeline,
        embeddings: EmbeddingService,
        index_manager: IndexManager,
    ) -> None:
        self.db = db
        self.settings = settings
        self.pipeline = pipeline
        self.embeddings = embeddings
        self.index_manager = index_manager
        self._tasks: set[asyncio.Task] = set()
        self._semaphore = asyncio.Semaphore(1)  # one ingestion job at a time per process

    # ------------------------------------------------------------------ job creation
    async def create_job(
        self,
        *,
        source_code: str,
        connector: str,
        params: dict[str, Any],
        requested_by: int | None,
    ) -> uuid.UUID:
        async with self.db.session() as s:
            source = await SourceRepository(s).get_by_code(source_code)
            if source is None or not source.is_active:
                raise NotFoundError(f"Unknown or inactive source '{source_code}'")
            job = await IngestionJobRepository(s).create(
                source_code=source_code, connector=connector, params=params, requested_by=requested_by
            )
            return job.id

    async def save_uploads(self, job_key: str, files: list[tuple[str, bytes]]) -> list[str]:
        """Validate and persist uploaded files; returns paths relative to the data dir."""
        if not files:
            raise ValidationFailedError("No files uploaded")
        if len(files) > self.settings.security.max_upload_files:
            raise ValidationFailedError(f"At most {self.settings.security.max_upload_files} files per request")
        target = self.settings.paths.upload_dir / job_key
        target.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for name, content in files:
            fname = safe_filename(name)
            validate_file(
                fname, content,
                allowed_extensions=self.settings.ingestion.allowed_extensions,
                max_bytes=self.settings.ingestion.max_file_mb * 1024 * 1024,
            )
            path = target / fname
            path.write_bytes(content)
            saved.append(str(path.resolve().relative_to(self.settings.paths.data_dir.resolve())))
        return saved

    def _connector(self, source_type: str, connector: str, params: dict[str, Any]) -> SourceConnector:
        st = SourceType(source_type)
        hints = params.get("hints") or {}
        if connector in ("local", "upload"):
            return LocalFilesConnector(
                source_type=st,
                allowed_root=self.settings.paths.data_dir,
                paths=[Path(p) for p in params.get("paths", [])],
                allowed_extensions=self.settings.ingestion.allowed_extensions,
                max_bytes=self.settings.ingestion.max_file_mb * 1024 * 1024,
                default_hints=hints,
            )
        if connector == "url_list":
            return HttpUrlConnector(
                source_type=st, urls=list(params.get("urls", [])), settings=self.settings.ingestion,
                default_hints=hints,
            )
        raise ValidationFailedError(f"Unknown connector '{connector}'")

    # ------------------------------------------------------------------ execution
    def start_in_background(self, job_id: uuid.UUID) -> None:
        task = asyncio.create_task(self.run_job(job_id), name=f"ingestion-{job_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def run_job(self, job_id: uuid.UUID) -> dict[str, Any]:
        async with self._semaphore:
            async with self.db.session() as s:
                repo = IngestionJobRepository(s)
                job = await repo.get(job_id)
                if job is None:
                    raise NotFoundError(f"Job {job_id} not found")
                source = await SourceRepository(s).get_by_code(job.source_code)
                await repo.mark_running(job_id)
                source_code, connector_name, params = job.source_code, job.connector, dict(job.params)
                source_type = source.source_type if source else "other"
            stats: dict[str, Any] = {}
            try:
                connector = self._connector(source_type, connector_name, params)
                ingest = await self.pipeline.run(job_id, source_code, connector)
                stats = ingest.to_dict()
                for outcome, n in ingest.outcomes.items():
                    INGESTED_DOCS.labels(source_code, outcome).inc(n)
                stats["embedding"] = await self.embeddings.embed_pending()
                if stats["embedding"]["embedded"] or ingest.chunks_deactivated:
                    try:
                        build = await self.index_manager.build(full=False, reason=f"job {job_id}")
                        stats["index"] = {"version": build.version, "build_type": build.build_type,
                                          "vectors": build.vector_count}
                    except ConflictError:
                        stats["index"] = {"deferred": "another build in progress; reconcile will catch up"}
                failed = ingest.outcomes.get(Outcome.FAILED, 0)
                ok = sum(ingest.outcomes.values()) - failed
                embed_failed = stats["embedding"]["failed"]
                status = (
                    JobStatus.SUCCEEDED if failed == 0 and embed_failed == 0
                    else JobStatus.PARTIALLY_FAILED if ok > 0
                    else JobStatus.FAILED
                )
                error = (
                    f"{embed_failed} chunks failed to embed (check the embedding model); they are "
                    "retried on the next ingestion or `scripts/build_index.py` run"
                    if embed_failed else None
                )
            except Exception as exc:
                log.exception("ingestion_job_failed", job_id=str(job_id))
                status, error = JobStatus.FAILED, f"{type(exc).__name__}: {getattr(exc, 'message', str(exc))}"[:2000]
            async with self.db.session() as s:
                await IngestionJobRepository(s).finish(job_id, status=status, stats=stats, error=error)
            log.info("ingestion_job_finished", job_id=str(job_id), status=status, stats=stats)
            return {"status": status.value, "stats": stats, "error": error}

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
