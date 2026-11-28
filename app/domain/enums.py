from __future__ import annotations

from enum import StrEnum


class SourceType(StrEnum):
    ICAR = "icar"
    KVK = "kvk"
    CIBRC = "cibrc"
    OTHER = "other"


class DocumentType(StrEnum):
    CROP_MANAGEMENT = "crop_management_guide"
    PEST_DISEASE_ADVISORY = "pest_disease_advisory"
    PESTICIDE_REGISTRATION = "pesticide_registration"
    SEASONAL_ADVISORY = "seasonal_advisory"
    FERTILIZER_RECOMMENDATION = "fertilizer_recommendation"
    VARIETY_INFORMATION = "variety_information"
    RESEARCH_PUBLICATION = "research_publication"
    GENERAL = "general"


class BlockKind(StrEnum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST_ITEM = "list_item"
    TABLE = "table"


class ChunkKind(StrEnum):
    PARENT = "parent"
    CHILD = "child"


class DocumentStatus(StrEnum):
    PENDING = "pending"
    PROCESSED = "processed"
    FAILED = "failed"
    DUPLICATE = "duplicate"
    SUPERSEDED = "superseded"


class EmbeddingStatus(StrEnum):
    PENDING = "pending"
    EMBEDDED = "embedded"
    FAILED = "failed"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIALLY_FAILED = "partially_failed"
    FAILED = "failed"


class IndexStatus(StrEnum):
    BUILDING = "building"
    READY = "ready"
    FAILED = "failed"
    RETIRED = "retired"


class Role(StrEnum):
    READER = "reader"
    INGESTOR = "ingestor"
    ADMIN = "admin"


class Intent(StrEnum):
    CROP_MANAGEMENT = "crop_management"
    PEST_MANAGEMENT = "pest_management"
    DISEASE_MANAGEMENT = "disease_management"
    NUTRIENT_MANAGEMENT = "nutrient_management"
    PESTICIDE_REGULATION = "pesticide_regulation"
    VARIETY_SELECTION = "variety_selection"
    IRRIGATION = "irrigation"
    WEATHER_SEASON = "weather_season"
    GENERAL_INFORMATION = "general_information"
    OUT_OF_SCOPE = "out_of_scope"


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    PARTIAL = "partial"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NEEDS_CLARIFICATION = "needs_clarification"
    OUT_OF_SCOPE = "out_of_scope"
    # LLMs unavailable / budget exhausted: return verified sources without a generated answer.
    SOURCES_ONLY = "sources_only"
