from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.domain.enums import DocumentType, SourceType

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class QueryFilters(BaseModel):
    crops: list[str] = Field(default_factory=list, max_length=10)
    states: list[str] = Field(default_factory=list, max_length=10)
    seasons: list[Literal["kharif", "rabi", "zaid"]] = Field(default_factory=list)
    source_types: list[SourceType] = Field(default_factory=list)
    document_types: list[DocumentType] = Field(default_factory=list)
    min_publication_year: int | None = Field(None, ge=1950, le=2100)

    @field_validator("crops", "states")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return [s.strip().lower()[:80] for s in v if s and s.strip()]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=4000, description="Farmer's question (English, Hindi or Hinglish)")
    language: Literal["en", "hi"] | None = Field(None, description="Response language; auto-detected if omitted")
    filters: QueryFilters | None = None
    include_debug: bool = Field(False, description="Include retrieval scores (admin only)")

    @field_validator("query")
    @classmethod
    def _sanitize(cls, v: str) -> str:
        v = _CONTROL.sub(" ", v)
        v = re.sub(r"\s+", " ", v).strip()
        if len(v) < 3:
            raise ValueError("query is too short")
        return v


class CitationOut(BaseModel):
    id: str
    title: str | None
    source_type: str
    publisher: str | None
    publication_date: date | None
    source_uri: str
    document_id: int
    chunk_ids: list[int]
    page_start: int | None
    page_end: int | None
    section: str
    excerpt: str


class AnswerPointOut(BaseModel):
    text: str
    citations: list[str]
    type: str


class AnalysisOut(BaseModel):
    intent: str
    language: str
    entities: dict[str, list[str]]
    used_llm: bool
    filter_level: str | None
    warnings: list[str]


class QueryResponse(BaseModel):
    request_id: str | None
    status: str
    language: str
    answer_markdown: str
    summary: str
    points: list[AnswerPointOut]
    applicability: dict[str, list[str]]
    missing_information: list[str]
    follow_up_question: str | None
    notices: list[str]
    citations: list[CitationOut]
    analysis: AnalysisOut
    timings_ms: dict[str, float]
    debug: dict[str, Any] | None = None
