from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import (
    ApiKey,
    IndexVersion,
    IngestionEvent,
    IngestionJob,
    LLMUsage,
    QueryLog,
)
from app.domain.enums import IndexStatus, JobStatus


def utcnow() -> datetime:
    return datetime.now(UTC)


class IngestionJobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self, *, source_code: str, connector: str, params: dict[str, Any], requested_by: int | None
    ) -> IngestionJob:
        job = IngestionJob(
            source_code=source_code,
            connector=connector,
            params=params,
            requested_by=requested_by,
            status=JobStatus.QUEUED.value,
            stats={},
        )
        self.session.add(job)
        await self.session.flush()
        return job

    async def get(self, job_id: uuid.UUID) -> IngestionJob | None:
        return await self.session.get(IngestionJob, job_id)

    async def mark_running(self, job_id: uuid.UUID) -> None:
        await self.session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(status=JobStatus.RUNNING.value, started_at=utcnow())
        )

    async def finish(
        self, job_id: uuid.UUID, *, status: JobStatus, stats: dict[str, Any], error: str | None
    ) -> None:
        await self.session.execute(
            update(IngestionJob)
            .where(IngestionJob.id == job_id)
            .values(status=status.value, stats=stats, error=error, finished_at=utcnow())
        )

    async def add_event(
        self,
        job_id: uuid.UUID,
        *,
        source_uri: str,
        outcome: str,
        document_id: int | None,
        message: str | None,
    ) -> None:
        self.session.add(
            IngestionEvent(
                job_id=job_id,
                source_uri=source_uri,
                outcome=outcome,
                document_id=document_id,
                message=(message or "")[:2000] or None,
            )
        )

    async def list(self, *, offset: int, limit: int) -> tuple[Sequence[IngestionJob], int]:
        total = await self.session.scalar(select(func.count(IngestionJob.id)))
        rows = await self.session.scalars(
            select(IngestionJob).order_by(IngestionJob.created_at.desc()).offset(offset).limit(limit)
        )
        return rows.all(), int(total or 0)

    async def events(self, job_id: uuid.UUID, *, limit: int = 200) -> Sequence[IngestionEvent]:
        rows = await self.session.scalars(
            select(IngestionEvent)
            .where(IngestionEvent.job_id == job_id)
            .order_by(IngestionEvent.id)
            .limit(limit)
        )
        return rows.all()

    async def fail_stale_running(self) -> int:
        """Called on startup: jobs left RUNNING by a crashed process are marked failed."""
        result = await self.session.execute(
            update(IngestionJob)
            .where(IngestionJob.status.in_([JobStatus.RUNNING.value, JobStatus.QUEUED.value]))
            .values(
                status=JobStatus.FAILED.value,
                error="Interrupted by process restart; re-submit the job (ingestion is idempotent).",
                finished_at=utcnow(),
            )
        )
        return result.rowcount or 0


class IndexVersionRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def next_version(self) -> int:
        current = await self.session.scalar(select(func.max(IndexVersion.version)))
        return int(current or 0) + 1

    async def create(self, **fields: Any) -> IndexVersion:
        row = IndexVersion(status=IndexStatus.BUILDING.value, **fields)
        self.session.add(row)
        await self.session.flush()
        return row

    async def get(self, version: int) -> IndexVersion | None:
        return await self.session.scalar(select(IndexVersion).where(IndexVersion.version == version))

    async def get_active(self) -> IndexVersion | None:
        return await self.session.scalar(select(IndexVersion).where(IndexVersion.is_active))

    async def ready_versions(self) -> Sequence[IndexVersion]:
        rows = await self.session.scalars(
            select(IndexVersion)
            .where(IndexVersion.status == IndexStatus.READY.value)
            .order_by(IndexVersion.version.desc())
        )
        return rows.all()

    async def activate(self, version: int) -> None:
        """Atomically switch the active version (partial unique index guarantees one active)."""
        await self.session.execute(
            update(IndexVersion).where(IndexVersion.is_active).values(is_active=False)
        )
        await self.session.flush()
        await self.session.execute(
            update(IndexVersion)
            .where(IndexVersion.version == version)
            .values(is_active=True, status=IndexStatus.READY.value, activated_at=utcnow())
        )

    async def mark(self, version: int, status: IndexStatus, error: str | None = None) -> None:
        values: dict[str, Any] = {"status": status.value}
        if error is not None:
            values["error"] = error[:4000]
        if status != IndexStatus.READY:
            values["is_active"] = False
        await self.session.execute(
            update(IndexVersion).where(IndexVersion.version == version).values(**values)
        )


class ApiKeyRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self, *, name: str, key_prefix: str, key_hash: str, roles: list[str],
        expires_at: datetime | None = None,
    ) -> ApiKey:
        row = ApiKey(
            name=name, key_prefix=key_prefix, key_hash=key_hash, roles=roles, expires_at=expires_at
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def get_by_hash(self, key_hash: str) -> ApiKey | None:
        return await self.session.scalar(
            select(ApiKey).where(ApiKey.key_hash == key_hash, ApiKey.is_active)
        )

    async def touch(self, key_id: int) -> None:
        await self.session.execute(
            update(ApiKey).where(ApiKey.id == key_id).values(last_used_at=utcnow())
        )

    async def revoke(self, key_id: int) -> None:
        await self.session.execute(update(ApiKey).where(ApiKey.id == key_id).values(is_active=False))


class QueryLogRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add(self, **fields: Any) -> None:
        self.session.add(QueryLog(**fields))


class UsageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add(self, **fields: Any) -> None:
        self.session.add(LLMUsage(**fields))

    async def cost_since(self, since: datetime) -> float:
        value = await self.session.scalar(
            select(func.coalesce(func.sum(LLMUsage.cost_usd), 0)).where(LLMUsage.created_at >= since)
        )
        return float(value or Decimal(0))

    async def tokens_by_provider_since(self, since: datetime) -> dict[str, int]:
        rows = await self.session.execute(
            select(LLMUsage.provider, func.sum(LLMUsage.input_tokens + LLMUsage.output_tokens))
            .where(LLMUsage.created_at >= since)
            .group_by(LLMUsage.provider)
        )
        return {r[0]: int(r[1] or 0) for r in rows.all()}
