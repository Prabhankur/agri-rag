from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl, model_validator

from app.domain.enums import DocumentType


class IngestionHints(BaseModel):
    """Operator-verified metadata applied to every document in the job."""

    title: str | None = Field(None, max_length=500)
    publication_date: date | None = None
    states: list[str] = Field(default_factory=list, max_length=40)
    districts: list[str] = Field(default_factory=list, max_length=40)
    seasons: list[Literal["kharif", "rabi", "zaid"]] = Field(default_factory=list)
    crops: list[str] = Field(default_factory=list, max_length=40)
    document_type: DocumentType | None = None
    publisher: str | None = Field(None, max_length=300)
    language: Literal["en", "hi"] | None = None


class IngestionRequest(BaseModel):
    source: str = Field(..., pattern=r"^[a-z0-9_\-]{2,64}$", examples=["icar", "kvk", "cibrc"])
    connector: Literal["local", "url_list"]
    paths: list[str] = Field(default_factory=list, max_length=500, description="Relative to the data directory")
    urls: list[HttpUrl] = Field(default_factory=list, max_length=200)
    hints: IngestionHints | None = None

    @model_validator(mode="after")
    def _check(self) -> IngestionRequest:
        if self.connector == "local" and not self.paths:
            raise ValueError("'paths' is required for the local connector")
        if self.connector == "url_list" and not self.urls:
            raise ValueError("'urls' is required for the url_list connector")
        for p in self.paths:
            if p.startswith("/") or ".." in p.split("/"):
                raise ValueError("paths must be relative to the data directory and not contain '..'")
        return self


class IngestionAccepted(BaseModel):
    job_id: uuid.UUID
    status: str
    status_url: str


class IngestionEventOut(BaseModel):
    source_uri: str
    outcome: str
    document_id: int | None
    message: str | None
    created_at: datetime


class IngestionJobOut(BaseModel):
    job_id: uuid.UUID
    source: str
    connector: str
    status: str
    stats: dict[str, Any]
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    events: list[IngestionEventOut] | None = None


class IndexRebuildResponse(BaseModel):
    version: int
    build_type: str
    vector_count: int
    tombstone_count: int
    bm25_doc_count: int
    seconds: float
