"""Prometheus metrics. Names follow `agri_rag_<subsystem>_<what>_<unit>`.

The split between *retrieval* metrics (empty results, top scores, filter relaxations) and
*generation* metrics (abstentions, safety removals, citation failures) is what lets an operator
tell a retrieval failure from a generation failure (see docs/ARCHITECTURE.md §Observability).
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry(auto_describe=True)

_LAT_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32)

# --- HTTP -------------------------------------------------------------------------------
HTTP_REQUESTS = Counter(
    "agri_rag_http_requests_total", "HTTP requests", ["method", "route", "status"], registry=REGISTRY
)
HTTP_LATENCY = Histogram(
    "agri_rag_http_request_seconds", "HTTP latency", ["method", "route"],
    buckets=_LAT_BUCKETS, registry=REGISTRY,
)

# --- Query pipeline ---------------------------------------------------------------------
STAGE_LATENCY = Histogram(
    "agri_rag_stage_seconds", "Pipeline stage latency",
    ["stage"], buckets=_LAT_BUCKETS, registry=REGISTRY,
)
QUERIES = Counter(
    "agri_rag_queries_total", "Queries by final answer status", ["status", "language"], registry=REGISTRY
)
RETRIEVAL_EMPTY = Counter(
    "agri_rag_retrieval_empty_total", "Queries where hybrid retrieval returned nothing", registry=REGISTRY
)
RETRIEVAL_RESULTS = Histogram(
    "agri_rag_retrieval_candidates", "Candidates per retriever", ["retriever"],
    buckets=(0, 1, 5, 10, 20, 50, 100), registry=REGISTRY,
)
FILTER_RELAXATIONS = Counter(
    "agri_rag_filter_relaxations_total", "Metadata filter level actually used", ["level"], registry=REGISTRY
)
RERANK_TOP_SCORE = Histogram(
    "agri_rag_rerank_top_score", "Best final score after reranking",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), registry=REGISTRY,
)
ABSTENTIONS = Counter(
    "agri_rag_abstentions_total", "Answers withheld", ["reason"], registry=REGISTRY
)
SAFETY_ACTIONS = Counter(
    "agri_rag_safety_actions_total", "Post-generation safety interventions", ["action"], registry=REGISTRY
)
CITATION_ERRORS = Counter(
    "agri_rag_citation_errors_total", "Claims citing unknown or unsupported sources", registry=REGISTRY
)

# --- LLM --------------------------------------------------------------------------------
LLM_LATENCY = Histogram(
    "agri_rag_llm_seconds", "LLM call latency", ["provider", "task"],
    buckets=_LAT_BUCKETS, registry=REGISTRY,
)
LLM_TOKENS = Counter(
    "agri_rag_llm_tokens_total", "LLM tokens", ["provider", "direction"], registry=REGISTRY
)
LLM_COST = Counter("agri_rag_llm_cost_usd_total", "LLM spend (USD)", ["provider"], registry=REGISTRY)
LLM_ERRORS = Counter(
    "agri_rag_llm_errors_total", "LLM provider errors", ["provider", "error_type"], registry=REGISTRY
)
LLM_FALLBACKS = Counter(
    "agri_rag_llm_fallbacks_total", "Requests served by a non-primary provider", ["task"], registry=REGISTRY
)
CIRCUIT_STATE = Gauge(
    "agri_rag_llm_circuit_open", "1 if the provider circuit breaker is open", ["provider"], registry=REGISTRY
)

# --- Ingestion / index ------------------------------------------------------------------
INGESTED_DOCS = Counter(
    "agri_rag_ingestion_documents_total", "Documents by ingestion outcome", ["source", "outcome"],
    registry=REGISTRY,
)
EMBEDDED_CHUNKS = Counter("agri_rag_embedded_chunks_total", "Chunks embedded", registry=REGISTRY)
INDEX_VERSION = Gauge("agri_rag_index_version", "Active index version", registry=REGISTRY)
INDEX_VECTORS = Gauge("agri_rag_index_vectors", "Vectors in the active dense index", registry=REGISTRY)
INDEX_BUILD_SECONDS = Histogram(
    "agri_rag_index_build_seconds", "Index build duration", ["build_type"],
    buckets=(1, 5, 15, 60, 300, 900, 3600), registry=REGISTRY,
)
