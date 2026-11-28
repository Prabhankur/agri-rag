# Agri-RAG Architecture

> Status: implemented and tested with synthetic fixtures and test doubles. **No retrieval or
> answer-quality numbers are claimed.** Measure them with `scripts/evaluate_rag.py` on an
> expert-validated dataset built from your own corpus (see `data/eval/README.md`).

## 1. Goals and design principles

| Principle | How it shows up in the code |
|---|---|
| Correctness and safety over fluency | Deterministic gates around every LLM call, per-claim verification of doses and chemicals, abstention, sources-only fallback |
| Every claim traceable | `answer → citation → chunk_id → document (version, source_uri, stored original, page)` |
| Deterministic where possible | Entity extraction, classification, language detection, filtering, fusion and safety checks are rule-based; LLMs are used only for language understanding and synthesis |
| Postgres is the source of truth | FAISS and BM25 are derived, versioned, checksummed artefacts that can always be rebuilt |
| Replaceable parts | Embedder, reranker, LLM providers, connectors, parsers and chunker sit behind small interfaces, wired in one composition root (`app/services/container.py`) |
| Runs locally first | Postgres + Python on a laptop; models on CPU; Docker Compose for single-host deployment |

## 2. High-level architecture

See `docs/FLOWCHART.md` §1 for the diagram.

```
                 ┌──────────────── FastAPI (api/v1) ────────────────┐
 clients ──────▶ │ middleware → auth/RBAC/rate-limit → route handlers │
                 └──────┬───────────────┬───────────────┬────────────┘
                        ▼               ▼               ▼
                 QueryService    IngestionService  DocumentService      (services/)
                   │   │   │          │   │   │
   Stage 1 ◀───────┘   │   └──▶ Stage 3│   │   └──▶ IndexManager ──▶ FAISS + BM25 (indexes/vNNNNNN)
 QueryUnderstanding    ▼   AnswerGenerator   ▼                         ▲
        │        HybridRetriever →      IngestionPipeline              │ rebuild / recover
        │        CompositeReranker      (parse→clean→enrich→chunk)     │
        ▼              │                     │                         │
     LLMRouter ◀───────┴─────────────────────┼─────────────────────────┤
  (Gemini, DeepSeek,                         ▼                         │
   Qwen, OpenAI)                PostgreSQL (documents, chunks, vectors, jobs, index_versions, logs)
```

### Layering

| Layer | Package | Depends on |
|---|---|---|
| API (transport) | `app/api`, `app/schemas`, `app/main.py` | services, schemas |
| Services (use cases) | `app/services` | domain components, repositories |
| Domain components | `app/ingestion`, `app/retrieval`, `app/generation`, `app/llm`, `app/embeddings`, `app/evaluation` | `app/domain`, `app/core` |
| Persistence | `app/database` (models, repositories, session) | SQLAlchemy |
| Shared kernel | `app/domain` (dataclasses, enums), `app/core` (config, logging, exceptions, security, metrics) | — |

Route handlers contain no business logic. They validate input, call one service, and map the result to a response schema.

## 3. Component responsibilities

| Component | File(s) | Responsibility |
|---|---|---|
| `Settings` | `core/config.py` | Typed, environment-driven configuration, plus the YAML file of LLM providers |
| Exceptions | `core/exceptions.py` | One hierarchy. Each error has a stable `code` and HTTP status. LLM errors are split into transient and permanent |
| Logging | `core/logging.py` | structlog JSON logs, request-id propagation, secret redaction |
| Metrics | `core/observability.py` | Prometheus registry (HTTP, stages, retrieval, LLM, ingestion, index) |
| Security | `core/security.py`, `core/injection.py` | API-key HMAC auth, RBAC, token-bucket rate limiting, prompt-injection heuristics |
| Connectors | `ingestion/connectors/*` | Fetch bytes: local files (path-traversal safe, sidecar metadata) and an allow-listed URL list (SSRF-safe, robots.txt) |
| Parsers | `ingestion/parsers/*` | PDF (pdfplumber, headings from font size, tables), HTML (boilerplate stripped), CSV/XLSX (one row = one self-describing record), TXT/MD |
| Cleaners | `ingestion/cleaners/*` | Normalisation, quality gate, exact and near-duplicate detection |
| Enrichment | `ingestion/enrichment/*` | Lexicon entity extraction (EN/HI/Hinglish/scientific names), document type, language, publication date |
| Source profiles | `ingestion/sources.py` | ICAR/KVK/CIBRC conventions (publisher, coverage, CIBRC header mapping, warnings) |
| Chunker | `ingestion/chunkers/hierarchical.py` | Structure-aware parent/child chunks that keep recommendations intact |
| Pipeline | `ingestion/pipeline.py` | Orchestrates one document per transaction; versioning and deduplication |
| Embeddings | `embeddings/*` | `EmbeddingProvider` interface, bge-m3 implementation, `EmbeddingService` (pending → embedded) |
| Dense index | `retrieval/dense/faiss_index.py` | HNSW with external ids, filtered search, persistence |
| Sparse index | `retrieval/sparse/*` | Agriculture-aware tokenizer, bm25s index with masking |
| Fusion | `retrieval/fusion/rrf.py` | Weighted RRF |
| Index manager | `retrieval/index_manager.py` | Versioned builds, checksums, activation, recovery, reconciliation, hot reload |
| Retriever | `retrieval/pipeline.py` | Filter-relaxation ladder, dense + sparse search, fusion, diversity cap |
| Reranker | `retrieval/reranking/*` | Cross-encoder (or LLM / RRF fallback) relevance plus metadata suitability |
| LLM layer | `llm/*` | Provider adapters, router, circuit breaker, token and budget manager |
| Generation | `generation/*` | Stage 1 understanding, prompt context, Stage 3 generation, safety validator, bilingual strings |
| Evaluation | `evaluation/*` | Dataset schema, metrics, stage-wise runner |

## 4. Data flow

### 4.1 Ingestion (FLOWCHART §2)
1. `POST /ingestion` (or the CLI) creates an `ingestion_jobs` row, then the job runs as a background task. One job runs at a time per process.
2. The connector yields `RawDocument`s. Fetch problems come back as `FetchFailure` records, so one bad URL does not abort the job.
3. Each document is validated (extension, size, magic bytes), hashed, checked for changes and duplicates, parsed in a worker thread, passed through the quality gate, enriched and chunked.
4. A single transaction then does all of the following:
   - inserts the new document version;
   - marks the previous version superseded and deactivates its chunks;
   - inserts the parent chunks and then the child chunks.
5. `EmbeddingService` embeds the pending child chunks in batches. Vectors and the `embedded` status are written in the same transaction.
6. `IndexManager.build(full=False)` produces a new index version and activates it.

### 4.2 Query (FLOWCHART §3–§5)
Stage 1 → retrieval → hydration (Postgres) → reranking → evidence gate → Stage 3 → safety validation → response + `query_logs` row.

## 5. Database design

All tables are created by Alembic migration `0001` (`migrations/versions/0001_initial_schema.py`).

| Table | Purpose | Key constraints and indexes |
|---|---|---|
| `sources` | Registry of knowledge sources (`icar`, `kvk`, `cibrc`, …) with a reliability prior. New sources are rows, not code | `code` unique |
| `documents` | One row per *version* of a source document. Columns: provenance (`source_uri`, `stored_path`, `content_hash`, `text_hash`, `simhash`), metadata (type, language, publisher, `publication_date`, `states[]`, `seasons[]`, `crops[]`, `entities` JSONB, `metadata` JSONB), lifecycle (`version`, `is_current`, `status`, `superseded_by_id`) | Unique `(source_uri, version)`; partial unique index on `source_uri WHERE is_current` (at most one current version); GIN on `crops` and `states`; index on `content_hash` |
| `chunks` | Parent and child chunks. `id` **is** the FAISS vector id. Columns: `parent_id`, `heading_path[]`, pages, entities, `crops/states/seasons[]`, `is_recommendation_block`, `contains_table`, `flags[]`, `is_active`, `embedding_status` | Unique `(document_id, kind, ordinal)`; partial index on pending active children; GIN on `crops` and `states` |
| `chunk_embeddings` | float32 vectors per `(chunk_id, model_name)` | PK `(chunk_id, model_name)`: several models can coexist during a migration |
| `ingestion_jobs` / `ingestion_events` | Job lifecycle, stats and per-document outcomes (audit trail) | FK cascade from events to jobs |
| `index_versions` | Every build: type, parent version, model, counts, `path`, `manifest_sha256`, status | `version` unique; partial unique on `is_active WHERE is_active` (exactly one active) |
| `api_keys` | HMAC of each key, roles, expiry, last use | `key_hash` unique |
| `query_logs` | Per-query trace: query hash (raw text optional), intent, entities, retrieved ids and score breakdowns, cited ids, safety actions, stage latencies, providers, tokens, cost, index version | Index on `created_at` |
| `llm_usage` | One row per provider call, including failures (tokens, cost, latency, error type) | Indexes on `created_at` and `(provider, created_at)` |

**Why versions instead of in-place updates?** An answer given last month cites chunk ids that must still resolve to the text that was shown. Superseded chunks are deactivated, never deleted.

## 6. Chunking strategy

### 6.1 What we do (structure-aware, recommendation-preserving, hierarchical)
1. **Sections are hard boundaries.** Parsers produce `Section(heading_path, blocks)`. A chunk never crosses a heading, so "Wheat > Yellow rust" text cannot merge with "Wheat > Aphids".
2. **Atomic recommendation spans.** A block is a *recommendation core* if it states a dose (number + unit + per-area/volume, a formulation such as "20% SC", or "a.i."), or names a pesticide or fertilizer together with an application verb. The span then grows:
   - backwards, to take in a short lead-in line ending with ":" (for example "For control of stem borer:");
   - forwards, over list items and lines with application, dose or safety cues (precautions, waiting period, "do not…").

   The whole span is one unit, so the dose, target crop and pest, method, precautions and waiting period stay together (`tests/unit/test_chunker.py::test_recommendation_block_stays_together`).
3. **Self-describing table rows.** Tables are rendered row by row as `Header: value; Header: value`. A CIBRC row therefore carries its pesticide, crop, pest, dose (with the unit from the header) and waiting period, and rows can be split *between* rows without losing meaning.
4. **Parents** (≤ 1500 tokens) pack consecutive units of one section and give the LLM context. **Children** (target 350, max 512) are embedded and searched. At generation time, children with the same parent are merged into one source that shows the parent text.
5. **Overlap** (50 tokens, sentence-aligned) applies only between prose chunks. It is never added to an atomic unit, so a dose never appears half-copied in a neighbouring chunk.
6. **Oversized atomic spans** (> 900 tokens) are split at sentence or row boundaries, and the span's first sentence (usually the target crop and pest) is repeated at the head of every piece.
7. **Contextual headers.** The text that is embedded and BM25-indexed is `title > heading path` plus the chunk text plus canonical entity names. The displayed and cited text is the original chunk.
8. Sections below 30 tokens are folded into the next section, with their heading kept as text.

All sizes are configurable (`CHUNKING__*`). Token counts use a fast heuristic calibrated loosely to the XLM-R tokenizer used by bge-m3; `HFTokenCounter` gives exact counts.

### 6.2 Alternatives considered

| Approach | Pros | Cons for this domain | Verdict |
|---|---|---|---|
| Fixed-size character/token windows | Trivial, predictable | Splits dose tables and recommendations mid-sentence; crop and pest end up in a different chunk from the dose | Rejected |
| Recursive character splitting (paragraph → sentence) | Better boundaries | Still unaware of headings and tables; no parent context | Baseline only |
| Sentence-window retrieval | Precise matching | One sentence ("Spray 2 ml/l") loses its crop and pest; relies entirely on the window | Partly adopted (parent context) |
| Semantic chunking (split where embedding similarity drops) | Topic-coherent | Costs an embedding pass per sentence; unstable boundaries; ignores tables; not deterministic across model changes | Rejected for v1 |
| LLM / proposition chunking | High-quality atomic facts | Expensive, slow, non-deterministic, and **can paraphrase doses**, which is unacceptable here | Rejected |
| **Structure-aware hierarchical + atomic recommendations (ours)** | Keeps safety-critical context together, deterministic, cheap, gives parent context | Depends on parser quality (headings and tables); heuristics need tuning per source | **Chosen** |

## 7. Embedding model

* **Default: `BAAI/bge-m3`.** It is multilingual (Hindi and English are in its training languages), produces 1024-dim dense vectors and accepts long inputs (up to 8192 tokens), and it runs on CPU through sentence-transformers.
* **About AgriParam.** BharatGen's AgriParam is a *generative* LLM (fine-tuned from Param-1-2.9B-Instruct), not a sentence-embedding model. It could later be:
  - adapted into an embedder (contrastive fine-tuning), or
  - used as an extra LLM provider.

  Both need validation. The `EmbeddingProvider` interface makes either change local.
* **Changing the model.**
  1. Set `EMBEDDING__MODEL_NAME` and `EMBEDDING__DIMENSION`.
  2. Run `python scripts/build_index.py --reembed`.

  Vectors are keyed by model name, and index manifests record the model; loading an index built with a different model is refused.
* Alternatives (`intfloat/multilingual-e5-large`, IndicSBERT-style models, hosted embedding APIs) are drop-in replacements behind the same interface. Pick one only after a measured comparison on your evaluation set.

## 8. FAISS + HNSW indexing

* **Index type.** `IndexIDMap2(IndexHNSWFlat(d, M, METRIC_INNER_PRODUCT))` over L2-normalised vectors, so inner product equals cosine similarity.
* **Defaults** (configurable): `M=32`, `efConstruction=200`, `efSearch=128`. Raising `efSearch` improves recall at the cost of latency. Tune it on the evaluation set.
* **Memory (arithmetic, not a benchmark).**
  - Per vector: 1024 × 4 B (vector) + about M × 2 × 4 B (level-0 links), roughly 4.4 KB.
  - 100k chunks ≈ 0.44 GB; 1M chunks ≈ 4.4 GB per process holding the index.
* **External ids = Postgres `chunks.id`.** No separate id map can drift out of sync.
* **Metadata filtering.** An in-memory `ChunkMetadataStore` (crops, states, seasons, source, doc type, year) computes the allowed ids:
  - allowed set ≤ 5000: exact inner products over the reconstructed vectors (with a very restrictive selector, HNSW search can miss results);
  - larger allowed set: `SearchParametersHNSW(sel=IDSelectorBatch)`.
* **Deletion.** HNSW cannot remove vectors. Superseded chunks are *tombstoned*: they are left out of the metadata store, so they are filtered at query time, and they are physically dropped at the next full rebuild. A full rebuild is forced when tombstones exceed `INDEX__REBUILD_TOMBSTONE_RATIO` (default 20%).

### 8.1 PostgreSQL ↔ FAISS synchronisation and recovery
1. Vectors are persisted in Postgres (`chunk_embeddings`) *before* any index build. FAISS is a cache of Postgres.
2. A build reads active, embedded child chunks and their vectors and writes a **new immutable directory** `indexes/v000042/`:
   - `dense.faiss`
   - `sparse/` (BM25)
   - `meta.json`
   - `manifest.json` (SHA-256 of every file, plus model, dimension, counts and `max_chunk_id`)

   The files are written to a temp directory, fsynced and atomically renamed.
3. In one transaction: the version row is marked `READY`, the manifest checksum is stored, and the version is made active (a partial unique index guarantees exactly one active version).
4. The in-memory bundle is swapped by reference. In-flight queries keep using the old bundle.
5. **Startup recovery.** Load the active version and verify its checksums. If that fails, mark it `FAILED` and try older `READY` versions. If none works, run a full rebuild from Postgres (no re-embedding needed). This is tested in `tests/integration/test_ingestion_index.py`.
6. **Reconciliation.** After loading, the indexed id set is compared with Postgres. Missing or extra chunks (for example after a crash between commit and build) trigger an incremental build.
7. **Concurrency.** A Postgres advisory lock serialises builds across processes. Workers poll the active version (`INDEX__RELOAD_CHECK_SECONDS`) and hot-reload.
8. Each query re-checks `is_active` when it hydrates chunks, so a chunk deactivated after the last build is never shown.
9. Old versions beyond `INDEX__KEEP_VERSIONS` are retired and deleted.

### 8.2 FAISS vs pgvector vs dedicated vector databases

| Option | Strengths | Weaknesses | Fit here |
|---|---|---|---|
| **FAISS (in-process) + Postgres** | Very fast; full control of the HNSW parameters; exact search for small filtered sets; no extra service; works offline | We own persistence, versioning, sync, recovery and replication; the index is held in each process's memory | **Chosen.** The corpus (ICAR, KVK and CIBRC advisories) is likely in the 10^4–10^6 chunk range, updates are batch, and explicit versioning gives reproducible evaluations (`index_version` in every query log) |
| pgvector (HNSW in Postgres) | One system; transactional consistency; SQL filters in the same query | Filtered ANN plus large-table vacuum and index-build costs compete with OLTP load; less control over search internals | Good alternative. `chunk_embeddings` already holds the vectors, so migrating means adding a `vector` column and an HNSW index |
| Qdrant / Weaviate / Milvus | Payload filtering built in, horizontal scaling, snapshots, managed offerings | Another stateful service to secure, back up and keep consistent with Postgres; network hop | Use when the corpus or QPS outgrows a single host, or for multi-tenant isolation |
| Elasticsearch / OpenSearch | BM25 and kNN in one engine; mature ops | Heavy (JVM); kNN tuning less flexible | Use if the sparse side needs incremental updates at scale |

## 9. Hybrid retrieval

* **Dense:** bge-m3 query embedding, then HNSW top 50.
* **Sparse:** BM25 (bm25s, k1=1.2, b=0.75) top 50 with an agriculture-aware tokenizer:
  - keeps `lambda-cyhalothrin` and its parts, `2,4-d`, `hd3086` from "HD-3086", and `20sc` from "20% SC";
  - removes English and Hindi stop-words;
  - the query is expanded with lexicon aliases, so `dhan` also matches `rice`/`paddy`/`धान`;
  - each chunk's BM25 text includes its canonical entity names.
* **Filter ladder:** strict → soft (chunks with no value for the field pass) → none, stopping at the first level with ≥ 3 results. The level used is reported to the generator, which tells the user when guidance is not specific to their region.
* **Fusion:** weighted RRF, `score = Σ_r w_r / (k + rank_r)`, `k = 60`, weights `RETRIEVAL__DENSE_WEIGHT` and `RETRIEVAL__SPARSE_WEIGHT`. Ranks avoid calibrating cosine against BM25 scales.
* **Deduplication:** within each list; across lists by chunk id; diversity cap of `max_chunks_per_parent=2`.
* Candidate pool 30 → **top 10 reranked** → final top 5 (configurable).

## 10. Reranking

### 10.1 Cross-encoder vs LLM reranker

| Criterion | Cross-encoder (`BAAI/bge-reranker-v2-m3`) | LLM reranker |
|---|---|---|
| Cost | Fixed compute only; no per-token fees | Per-token fees on every query (passages + prompt), about 10 × passage tokens |
| Latency | One forward pass per (query, passage); 10 pairs is a small CPU batch and much faster on GPU | An extra network round-trip plus generation; adds to the generation call |
| Accuracy | Purpose-trained for relevance; multilingual | Can reason about agronomic suitability, but scores are less calibrated and vary with prompt and model |
| Determinism | Deterministic | Non-deterministic; output may need parsing and retries |
| Scalability | Scales with your hardware; batchable | Bound by provider rate limits and budget; shares quota with generation |
| Failure modes | Domain shift (not tuned on agriculture) | Provider outage, prompt injection from passages, JSON errors |

**Production choice: cross-encoder** (default `RERANKER__PROVIDER=cross_encoder`). The LLM reranker exists (`llm`) for experiments and low-traffic deployments without CPU headroom. `none` uses normalised RRF scores; with `none`, the evidence threshold becomes meaningless, so do not use it in production.

### 10.2 Composite score
`final = Σ w_i · s_i / Σ w_i`, with all components in [0, 1]:

| Component | Default weight | Rule |
|---|---|---|
| relevance | 0.60 | Cross-encoder sigmoid score |
| crop | 0.12 | 1 match; 0.6 passage has no crop tag; 0 different crop (plus ×0.5 penalty); 0.5 query names no crop |
| geography | 0.10 | 1 same state; 0.7 national or untagged; 0.2 other state |
| season | 0.06 | 1 / 0.7 / 0.3 (same / untagged / other) |
| reliability | 0.07 | Source prior: CIBRC 1.0, ICAR 0.95, KVK 0.85, other 0.5 (configurable priors, **not** measured accuracies) |
| freshness | 0.05 | `0.5^(age_years / 8)`; unknown date 0.5 |

The breakdown is returned in debug mode and stored in `query_logs.retrieved`.

## 11. Three-stage LLM orchestration

| Stage | Deterministic part | LLM part | Guard rails |
|---|---|---|---|
| 1 Understanding | Language detection, lexicon entities, rule intent, filters, dictionary expansion, clarification rule | Only in `llm` mode, or `auto` when the rules result is weak (no entities, romanised Hindi, vague or long query): JSON-schema output | Entities must appear in the query (directly or through a lexicon alias); reformulations and keywords may not add numbers or chemical names; the original query is always kept and searched; LLM failure falls back to the rules result |
| 2 Retrieval + rerank | Everything | Optional LLM reranker | Evidence gate: abstain without an LLM call when the best relevance is below `GENERATION__MIN_EVIDENCE_SCORE` |
| 3 Generation | Context building (parent grouping, fencing, injection exclusion), notices, rendering | Grounded JSON answer | `AnswerSafetyValidator` (§12); invalid JSON → one retry at temperature 0 → abstain |

Prompts are versioned (`PROMPT_VERSION`), and the version is logged with each query.

## 12. Generation safety layer
Each point the LLM returns must:
1. cite at least one source that was actually provided;
2. contain only numbers that appear in the cited sources' text (Devanagari digits normalised);
3. name only pesticides or fertilizers present in the cited sources (lexicon match plus a chemical-suffix heuristic);
4. cite a CIBRC source if it makes a regulatory claim (registered, banned, approved).

Failing points are **removed, never rewritten**. Each removal is logged as a safety action, the status becomes `partial` or `insufficient_evidence`, and the user is told that statements were removed. Fixed, reviewed, bilingual notices are added:
* the pesticide-safety notice for chemical intents;
* a non-CIBRC notice when a chemical recommendation is not backed by CIBRC;
* a regional notice when the filters had to be relaxed.

## 13. Multi-LLM routing and cost control
* **Providers** come from `config/llm_providers.yaml`: adapter, model id (verified dates recorded), priority, timeout, retries, context window, max output, JSON support, `max_tokens` parameter name, prices, daily token limit, optional task restriction. Secrets are named by environment variable only.
* **Adapters:**
  - `GeminiProvider`: native google-genai SDK; system instruction, JSON schema, thinking tokens counted as output.
  - `OpenAICompatibleProvider`: OpenAI, DeepSeek (`https://api.deepseek.com`), Qwen (workspace-specific DashScope endpoint).
* **Router:** decision table in `app/llm/router.py` and FLOWCHART §6.
  - Transient errors: exponential backoff with jitter, honouring `Retry-After`.
  - Permanent errors: trip the circuit breaker.
  - Quota errors: mark the provider exhausted until the next UTC day.
  - Context overflow: retry only on a larger-window provider.
  - Malformed requests: never fall back.
  - Global budget exceeded: stop immediately.
* **TokenManager:**
  - per-request token ceiling, per-provider daily token limits, global daily and monthly USD caps;
  - counters seeded from `llm_usage` at startup;
  - every call, including failures, is logged with tokens, cost, latency and error type.

## 14. Observability

### 14.1 Metrics (`GET /api/v1/metrics`, Prometheus)

| Area | Metrics |
|---|---|
| HTTP | `agri_rag_http_requests_total{route,status}`, `agri_rag_http_request_seconds` |
| Pipeline | `agri_rag_stage_seconds{stage}` (understanding, retrieval, rerank, generation, total), `agri_rag_queries_total{status,language}` |
| Retrieval health | `agri_rag_retrieval_empty_total`, `agri_rag_retrieval_candidates{retriever}`, `agri_rag_filter_relaxations_total{level}`, `agri_rag_rerank_top_score` |
| Generation health | `agri_rag_abstentions_total{reason}`, `agri_rag_safety_actions_total{action}`, `agri_rag_citation_errors_total` |
| LLM | `agri_rag_llm_seconds{provider,task}`, `agri_rag_llm_tokens_total`, `agri_rag_llm_cost_usd_total`, `agri_rag_llm_errors_total{error_type}`, `agri_rag_llm_fallbacks_total`, `agri_rag_llm_circuit_open` |
| Ingestion / index | `agri_rag_ingestion_documents_total{source,outcome}`, `agri_rag_embedded_chunks_total`, `agri_rag_index_version`, `agri_rag_index_vectors`, `agri_rag_index_build_seconds` |

`GET /metrics/summary` (admin) adds the index manifest, document and chunk counts, budget usage and circuit states.

### 14.2 Retrieval failures vs generation failures

| Symptom | Likely stage | Where to look |
|---|---|---|
| `retrieval_empty_total` rising, `abstentions{reason="no_retrieval"}` | Retrieval: corpus gap, tokenizer or lexicon miss, index not reloaded | `query_logs.retrieved` empty; check `index_version`; test the query's entities against the lexicon |
| `filter_relaxations{level="none"}` high | Retrieval: metadata gaps (KVK documents without `states`) | Ingestion warnings; add sidecar metadata |
| `rerank_top_score` distribution shifting low, `abstentions{reason="low_evidence"}` | Retrieval/rerank: query-corpus mismatch or reranker domain shift | Debug breakdowns; evaluation stage 1 vs stage 2 recall |
| Good top scores but `generator_insufficient` or many `safety_actions` | Generation: the LLM paraphrases or invents numbers, wrong language, prompt drift | `query_logs.safety_actions`, provider in `providers_used`, `prompt_version` |
| `citation_errors_total` rising | Generation: the model cites non-existent sources | Provider or model change; prompt version |
| `llm_fallbacks_total` or `circuit_open` | Provider availability | `llm_usage.error_type` by provider |

The evaluation runner automates this attribution offline (`failure_stage`: retrieval / reranking / generation).

## 15. API design
* Versioned under `/api/v1`, with OpenAPI docs in non-production environments.
* Uniform error envelope: `{error: {code, message, request_id, details}}`.
* `X-Request-ID` is propagated through logs, `query_logs` and `llm_usage`.
* Pagination: `page` and `page_size` (≤ 100) with `total`.
* Ingestion is asynchronous: `202` plus a `status_url`.
* Dependency injection: the composition root is attached to `app.state`; FastAPI dependencies resolve the container, the principal and role checks.

## 16. Scalability and deployment

| Scale | Topology | Notes |
|---|---|---|
| Pilot (one host) | `docker compose`: Postgres + 1 API container (1 uvicorn worker) | Index held in memory once; rate limiter and budget counters in-process |
| Moderate | N API replicas behind a load balancer; managed Postgres; shared volume or object storage for `indexes/` and `data/store` | Each replica hot-reloads the active version. Move the rate limiter and budget counters to Redis (interfaces are small). Run ingestion in a dedicated worker container (the same image running `scripts/ingest_documents.py`, or a queue such as Arq/Celery instead of in-process tasks) |
| Large | GPU inference service for the embedder and cross-encoder (TEI / Triton); vector DB or pgvector; OpenSearch for BM25; read replicas | The interfaces (`EmbeddingProvider`, `RelevanceScorer`, index manager) are the seams to replace |

Other deployment notes:
* Migrations: run `docker compose run api migrate` as a one-off job when using several replicas (set `MIGRATE_ON_START=0` on the API).
* Models: bake them into the image (`--build-arg PRELOAD_MODELS=1`) or mount a cache volume.
* The API container runs as non-root with a read-only root filesystem, `no-new-privileges` and all capabilities dropped.

## 17. Key decisions (ADR summary)

| # | Decision | Rationale | Revisit when |
|---|---|---|---|
| 1 | Postgres as source of truth, FAISS as a derived, versioned cache | Recoverability, reproducibility, simple backups | Corpus > ~10^7 chunks or real-time updates needed |
| 2 | bge-m3 embeddings | Multilingual, long input, open weights, CPU-capable | A domain-tuned embedder beats it on the evaluation set |
| 3 | Hierarchical structure-aware chunking with atomic recommendations | Safety-critical context must not be split | Evaluation shows recall loss on long sections |
| 4 | Cross-encoder reranker plus deterministic metadata scoring | Cost, latency, determinism, explainability | A GPU budget is unavailable, or LLM reranking proves better on evaluation |
| 5 | Rules first, LLM second for query understanding | Cost and determinism; LLM output validated against the query | Rules miss too many Hinglish or regional terms |
| 6 | Claim-level post-generation verification | LLMs can paraphrase doses; removal is safer than repair | — |
| 7 | Sources-only degradation when LLMs are unavailable | Never serve unverified synthesis | — |
| 8 | API keys with HMAC and RBAC (not OAuth) | Machine-to-machine clients (apps, KVK portals) | End-user accounts are needed (add OIDC at the gateway) |
