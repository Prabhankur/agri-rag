"""Framework-independent domain objects passed between pipeline stages.

These are deliberately plain dataclasses: they carry no database or HTTP concerns, which keeps
parsers, chunkers, retrievers and the generator unit-testable in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from app.domain.enums import BlockKind, ChunkKind, DocumentType, Intent, SourceType

ENTITY_FIELDS = ("crops", "pests", "diseases", "pesticides", "fertilizers", "locations", "seasons")


@dataclass(slots=True)
class RawDocument:
    """Bytes fetched from a source, before parsing."""

    source_type: SourceType
    source_uri: str
    content: bytes
    filename: str
    mime_type: str | None = None
    fetched_at: datetime | None = None
    # Hints supplied by the connector / operator (title, publication_date, states, language...)
    hints: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Block:
    kind: BlockKind
    text: str
    page: int | None = None
    level: int = 0  # heading level, 1 = top
    rows: list[list[str]] | None = None  # table rows, first row = header when has_header


@dataclass(slots=True)
class Section:
    heading_path: list[str]
    blocks: list[Block] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks if b.text)

    @property
    def pages(self) -> tuple[int | None, int | None]:
        pages = [b.page for b in self.blocks if b.page is not None]
        return (min(pages), max(pages)) if pages else (None, None)


@dataclass(slots=True)
class ParsedDocument:
    title: str | None
    sections: list[Section]
    page_count: int | None = None
    language: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections if s.text)


@dataclass(slots=True)
class EntitySet:
    crops: set[str] = field(default_factory=set)
    pests: set[str] = field(default_factory=set)
    diseases: set[str] = field(default_factory=set)
    pesticides: set[str] = field(default_factory=set)
    fertilizers: set[str] = field(default_factory=set)
    locations: set[str] = field(default_factory=set)
    seasons: set[str] = field(default_factory=set)

    def merge(self, other: EntitySet) -> EntitySet:
        return EntitySet(**{f: getattr(self, f) | getattr(other, f) for f in ENTITY_FIELDS})

    def is_empty(self) -> bool:
        return not any(getattr(self, f) for f in ENTITY_FIELDS)

    def to_dict(self) -> dict[str, list[str]]:
        return {f: sorted(getattr(self, f)) for f in ENTITY_FIELDS}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EntitySet:
        data = data or {}
        return cls(**{f: set(data.get(f) or []) for f in ENTITY_FIELDS})


@dataclass(slots=True)
class DocumentProfile:
    """Document-level enrichment result."""

    document_type: DocumentType
    entities: EntitySet
    publication_date: date | None
    language: str
    states: set[str]
    seasons: set[str]


@dataclass(slots=True)
class ChunkDraft:
    """A chunk produced by the chunker, not yet persisted."""

    kind: ChunkKind
    ordinal: int
    text: str
    token_count: int
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    entities: EntitySet = field(default_factory=EntitySet)
    parent_ordinal: int | None = None
    is_recommendation_block: bool = False
    contains_table: bool = False
    flags: list[str] = field(default_factory=list)

    @property
    def context_header(self) -> str:
        return " > ".join(h for h in self.heading_path if h)


@dataclass(slots=True)
class ChunkMeta:
    """Compact per-chunk metadata kept in memory alongside the indexes for filtering/scoring."""

    chunk_id: int
    document_id: int
    parent_id: int | None
    source_type: str
    document_type: str
    crops: tuple[str, ...] = ()
    states: tuple[str, ...] = ()
    seasons: tuple[str, ...] = ()
    pests: tuple[str, ...] = ()
    diseases: tuple[str, ...] = ()
    publication_year: int | None = None
    language: str = "en"


@dataclass(slots=True)
class MetadataFilter:
    crops: set[str] = field(default_factory=set)
    states: set[str] = field(default_factory=set)
    seasons: set[str] = field(default_factory=set)
    source_types: set[str] = field(default_factory=set)
    document_types: set[str] = field(default_factory=set)
    min_publication_year: int | None = None

    def is_empty(self) -> bool:
        return not (
            self.crops
            or self.states
            or self.seasons
            or self.source_types
            or self.document_types
            or self.min_publication_year
        )


@dataclass(slots=True)
class QueryAnalysis:
    original_query: str
    language: str
    intent: Intent
    entities: EntitySet
    dense_query: str
    sparse_query: str
    filters: MetadataFilter
    needs_clarification: bool = False
    clarification_question: str | None = None
    used_llm: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Candidate:
    """A chunk moving through retrieval → fusion → reranking."""

    chunk_id: int
    dense_rank: int | None = None
    dense_score: float | None = None
    sparse_rank: int | None = None
    sparse_score: float | None = None
    fused_score: float = 0.0
    relevance_score: float | None = None
    final_score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class EvidenceChunk:
    """A reranked chunk hydrated from the database, ready for prompting and citation."""

    chunk_id: int
    document_id: int
    text: str
    parent_text: str | None
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    source_type: str
    document_type: str
    title: str | None
    source_uri: str
    publisher: str | None
    publication_date: date | None
    states: list[str]
    seasons: list[str]
    crops: list[str]
    score: float
    score_breakdown: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    parent_id: int | None = None
    fused_score: float = 0.0
