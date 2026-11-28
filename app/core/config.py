"""Centralised, environment-driven configuration.

All tunables live here so that no module hardcodes model names, thresholds or secrets.
Settings are grouped into nested models; environment variables use ``SECTION__FIELD``.
LLM provider definitions live in a YAML file (``PATHS__LLM_PROVIDERS_FILE``) because they are
structured lists; secrets inside them are referenced by environment-variable name only.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseModel):
    name: str = "agri-rag"
    env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    log_json: bool = False
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(default_factory=list)


class DatabaseSettings(BaseModel):
    url: SecretStr = SecretStr("postgresql+asyncpg://agri:change-me@localhost:5432/agri_rag")
    pool_size: int = 10
    max_overflow: int = 5
    echo: bool = False


class PathSettings(BaseModel):
    data_dir: Path = Path("./data")
    index_dir: Path = Path("./indexes")
    upload_dir: Path = Path("./data/uploads")
    lexicon_file: Path | None = None  # defaults to the packaged seed lexicon
    llm_providers_file: Path = Path("./config/llm_providers.yaml")


class IngestionSettings(BaseModel):
    max_file_mb: int = 50
    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".html", ".htm", ".csv", ".xlsx", ".txt", ".md"]
    )
    http_timeout_seconds: float = 30.0
    user_agent: str = "AgriRAG-Ingestion/0.1 (+contact: set-in-config)"
    respect_robots_txt: bool = True
    # Only these domains may be fetched by the URL connector (SSRF protection).
    allowed_domains: list[str] = Field(
        default_factory=lambda: ["icar.org.in", "kvk.icar.gov.in", "ppqs.gov.in", "cibrc.gov.in"]
    )
    min_text_chars: int = 200
    max_garbage_ratio: float = 0.30
    near_duplicate_hamming: int = 3
    max_pdf_pages: int = 500


class ChunkingSettings(BaseModel):
    child_target_tokens: int = 350
    child_max_tokens: int = 512
    child_overlap_tokens: int = 50
    parent_max_tokens: int = 1500
    min_chunk_tokens: int = 30
    # A recommendation block (dose + crop + method + precautions) is never split unless it
    # exceeds this hard ceiling, in which case it is split at sentence boundaries with the
    # block's header repeated in every piece.
    atomic_block_max_tokens: int = 900


class EmbeddingSettings(BaseModel):
    provider: Literal["sentence_transformer"] = "sentence_transformer"
    model_name: str = "BAAI/bge-m3"
    dimension: int = 1024
    device: str = "cpu"
    batch_size: int = 16
    max_seq_length: int = 1024
    normalize: bool = True
    # bge-m3 does not require an instruction prefix for queries; kept configurable for
    # models (e.g. e5) that do.
    query_prefix: str = ""
    passage_prefix: str = ""


class IndexSettings(BaseModel):
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    # Trigger a full rebuild when this fraction of indexed vectors is tombstoned.
    rebuild_tombstone_ratio: float = 0.2
    keep_versions: int = 3
    reload_check_seconds: int = 30


class RetrievalSettings(BaseModel):
    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    candidate_pool: int = 30
    rerank_top_n: int = 10
    final_top_k: int = 5
    # strict: chunks must match every provided filter. soft: chunks with no value for a
    # field (generic / national guidance) also pass.
    filter_mode: Literal["strict", "soft"] = "soft"
    max_chunks_per_parent: int = 2


class RerankerSettings(BaseModel):
    provider: Literal["cross_encoder", "llm", "none"] = "cross_encoder"
    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"
    batch_size: int = 16
    max_length: int = 1024
    # Final score = weighted sum of components in [0, 1]; weights are normalised.
    weight_relevance: float = 0.60
    weight_crop: float = 0.12
    weight_geography: float = 0.10
    weight_season: float = 0.06
    weight_reliability: float = 0.07
    weight_freshness: float = 0.05
    freshness_half_life_years: float = 8.0
    source_reliability: dict[str, float] = Field(
        default_factory=lambda: {"cibrc": 1.0, "icar": 0.95, "kvk": 0.85, "other": 0.5}
    )


class GenerationSettings(BaseModel):
    temperature: float = 0.1
    max_output_tokens: int = 2048
    # If the best reranked relevance score is below this, abstain without calling the LLM.
    min_evidence_score: float = 0.25
    query_understanding_mode: Literal["llm", "rules", "auto"] = "auto"
    supported_languages: list[str] = Field(default_factory=lambda: ["en", "hi"])
    parent_context_max_tokens: int = 1200


class BudgetSettings(BaseModel):
    daily_usd_limit: float = 5.0
    monthly_usd_limit: float = 100.0
    max_tokens_per_request: int = 16000


class SecuritySettings(BaseModel):
    auth_enabled: bool = True
    api_key_pepper: SecretStr = SecretStr("dev-only-pepper-change-me")
    api_key_header: str = "X-API-Key"
    rate_limit_per_minute: int = 30
    rate_limit_burst: int = 10
    metrics_require_auth: bool = True
    max_query_chars: int = 1000
    max_upload_files: int = 20


class ObservabilitySettings(BaseModel):
    store_query_text: bool = False
    slow_request_ms: int = 5000


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app: AppSettings = Field(default_factory=AppSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    index: IndexSettings = Field(default_factory=IndexSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    reranker: RerankerSettings = Field(default_factory=RerankerSettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    observability: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @field_validator("security")
    @classmethod
    def _validate_security(cls, v: SecuritySettings) -> SecuritySettings:
        if len(v.api_key_pepper.get_secret_value()) < 16:
            raise ValueError("SECURITY__API_KEY_PEPPER must be at least 16 characters")
        return v

    def assert_production_safe(self) -> None:
        """Fail fast on insecure configuration when running in production."""
        if self.app.env != "production":
            return
        problems: list[str] = []
        if not self.security.auth_enabled:
            problems.append("auth is disabled")
        if "change-me" in self.security.api_key_pepper.get_secret_value():
            problems.append("API key pepper is the development default")
        if "change-me" in self.database.url.get_secret_value():
            problems.append("database password is the development default")
        if problems:
            raise RuntimeError("Insecure production configuration: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# LLM provider configuration (YAML)
# ---------------------------------------------------------------------------

TaskName = Literal["query_understanding", "rerank", "answer_generation", "evaluation"]


class ProviderConfig(BaseModel):
    name: str
    adapter: Literal["gemini", "openai_compatible"]
    model: str
    api_key_env: str
    priority: int = 100
    enabled: bool = True
    base_url: str | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 2
    context_window: int = 32000
    max_output_tokens: int = 4096
    supports_json_mode: bool = True
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    input_price_per_million: float = 0.0
    output_price_per_million: float = 0.0
    daily_token_limit: int | None = None
    tasks: list[TaskName] | None = None


class CircuitBreakerConfig(BaseModel):
    failure_threshold: int = 5
    recovery_timeout_seconds: float = 60.0
    half_open_max_calls: int = 1


class RetryConfig(BaseModel):
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0
    jitter: bool = True


class LLMRoutingConfig(BaseModel):
    providers: list[ProviderConfig] = Field(default_factory=list)
    circuit_breaker: CircuitBreakerConfig = Field(default_factory=CircuitBreakerConfig)
    retry: RetryConfig = Field(default_factory=RetryConfig)


def load_llm_routing_config(path: Path) -> LLMRoutingConfig:
    if not path.exists():
        return LLMRoutingConfig()
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return LLMRoutingConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
