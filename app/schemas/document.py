from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    source: str
    source_type: str
    source_uri: str
    title: str | None
    document_type: str
    language: str
    publisher: str | None
    publication_date: date | None
    states: list[str]
    seasons: list[str]
    crops: list[str]
    entities: dict[str, Any]
    version: int
    is_current: bool
    status: str
    page_count: int | None
    content_hash: str
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class ChunkOut(BaseModel):
    id: int
    kind: str
    ordinal: int
    parent_id: int | None
    text: str
    token_count: int
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    crops: list[str]
    states: list[str]
    seasons: list[str]
    is_recommendation_block: bool
    contains_table: bool
    is_active: bool
    embedding_status: str
    flags: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    checks: dict[str, Any]
