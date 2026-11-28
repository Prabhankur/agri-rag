# Agri-RAG: Verified Agricultural Advisories for Indian Farmers

A retrieval-augmented generation (RAG) backend that answers farmers' questions **only from verified Indian agricultural sources**:
* **ICAR**: research and crop-management guidance;
* **KVK**: local, seasonal advisories;
* **CIBRC**: pesticide registrations and label claims.

Every statement in an answer cites a source, and pesticide doses and chemical names are checked against the cited text before anything is returned.

> **Project status.** Complete, runnable codebase, tested with synthetic fixtures and test doubles (101 unit and integration tests, plus 2 opt-in real-model tests). **No retrieval or answer-quality metrics are claimed.** Build an expert-validated evaluation set from your own corpus and run `scripts/evaluate_rag.py` before reporting any performance figures.

---

## Highlights

| Area | What is implemented |
|---|---|
| Ingestion | Local, URL (allow-listed, SSRF-safe) and upload connectors. PDF/HTML/CSV/XLSX/TXT/MD parsers. Quality gate (including legacy Hindi font detection). Exact and near-duplicate detection. Versioned documents with provenance. Sidecar metadata |
| Processing | Lexicon entities (English/Hindi/Hinglish/scientific names): crop, pest, disease, pesticide, fertilizer, state, season. Rule-based document type, language and date. **Structure-aware hierarchical chunking that never splits a dose from its crop, pest, method, precautions and waiting period** |
| Retrieval | bge-m3 embeddings → FAISS HNSW. BM25 with an agriculture-aware tokenizer. Weighted RRF. strict → soft → none metadata filter ladder. Diversity cap |
| Reranking | Top 10 scored by cross-encoder (`bge-reranker-v2-m3`) plus crop, geography, season, source-reliability and freshness signals |
| LLM pipeline | Stage 1 query understanding (rules first, LLM output validated against the query), Stage 2 retrieval and reranking, Stage 3 grounded JSON answers. **Claim-level safety validation**, abstention, sources-only degradation |
| LLM routing | Gemini 3.1 Flash-Lite (primary), DeepSeek, Qwen, OpenAI behind one interface. Retries with backoff, circuit breakers, quota and budget enforcement, cost tracking |
| Index operations | Immutable, checksummed index versions. Atomic activation. Startup recovery, rollback and rebuild from Postgres. Incremental builds with tombstones. Hot reload across workers |
| API | FastAPI, `/api/v1`. API-key auth with RBAC, rate limiting, uniform error envelope, request ids, pagination, async ingestion jobs |
| Observability | Structured JSON logs with redaction, Prometheus metrics that separate retrieval failures from generation failures, per-query traces in Postgres |
| Delivery | Docker multi-stage image (non-root, read-only), docker-compose with Postgres, backup script, Alembic migrations |

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Architecture, data flow, DB design, chunking comparison, FAISS/HNSW and sync/recovery, FAISS vs pgvector vs vector DBs, reranker trade-offs, routing, observability, scaling, ADRs |
| [docs/FLOWCHART.md](docs/FLOWCHART.md) | Mermaid diagrams: system, ingestion, query, three-stage LLM, hybrid retrieval and RRF, fallback routing, error handling |
| [docs/SECURITY.md](docs/SECURITY.md) | Threat model, API security, secrets, prompt injection, ingestion security, privacy, **agricultural safety** |
| [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) | Data, model, retrieval, provider and infrastructure assumptions; limitations; decisions to validate |
| [docs/IMPLEMENTATION_PHASES.md](docs/IMPLEMENTATION_PHASES.md) | Phase-by-phase design, files, commands, tests, limitations |
| [data/eval/README.md](data/eval/README.md) | How to build the evaluation dataset |

## Architecture at a glance

```mermaid
flowchart LR
    Q[Farmer question] --> S1[Stage 1: understand and reformulate]
    S1 --> D[FAISS HNSW, bge-m3]
    S1 --> B[BM25]
    D --> F[RRF + metadata filters]
    B --> F
    F --> R[Top 10 → cross-encoder + crop/region/season/source/freshness]
    R --> G{Enough evidence?}
    G -- no --> A[Abstain / ask for clarification]
    G -- yes --> S3[Stage 3: grounded answer via LLM router]
    S3 --> V[Claim-level safety validation]
    V --> OUT[Answer + citations + safety notices]
```

## Quick start (local)

Requirements: Python ≥ 3.11 and PostgreSQL ≥ 14. The ML models download about 3 GB on first use.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ml]"                    # omit ",ml" to run tests without torch

cp .env.example .env                          # set DATABASE__URL, SECURITY__API_KEY_PEPPER, LLM keys
createdb agri_rag                             # or use docker compose (below)
alembic upgrade head

python scripts/create_api_key.py --name dev-admin --roles admin   # prints the key once
uvicorn app.main:get_app --factory --reload                        # http://localhost:8000/docs
```

## Quick start (Docker)

```bash
cp .env.example .env            # set POSTGRES_PASSWORD, SECURITY__API_KEY_PEPPER, LLM API keys
docker compose up -d --build
docker compose exec api python scripts/create_api_key.py --name admin --roles admin
curl -s localhost:8000/api/v1/health
```

## Ingesting documents

Put files under `data/raw/<source>/...` (paths are always relative to `PATHS__DATA_DIR`). You can attach verified metadata with a sidecar file next to each document:

```jsonc
// data/raw/kvk/ludhiana/wheat_advisory_week44.pdf.meta.json
{"states": ["Punjab"], "districts": ["Ludhiana"], "seasons": ["rabi"],
 "publication_date": "2026-10-28", "original_url": "https://kvk.icar.gov.in/...",
 "publisher": "KVK Ludhiana"}
```

```bash
python scripts/ingest_documents.py --source icar  --path raw/icar
python scripts/ingest_documents.py --source kvk   --path raw/kvk/ludhiana --states punjab --seasons rabi
python scripts/ingest_documents.py --source cibrc --path raw/cibrc --publication-date 2026-10
```

Or through the API, with an `ingestor` key:

```bash
curl -X POST localhost:8000/api/v1/ingestion -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"source":"icar","connector":"local","paths":["raw/icar"]}'
curl -X POST localhost:8000/api/v1/ingestion/upload -H "X-API-Key: $KEY" \
  -F source=kvk -F files=@advisory.pdf -F 'hints={"states":["Odisha"],"seasons":["kharif"]}'
curl "localhost:8000/api/v1/ingestion/status?job_id=<id>" -H "X-API-Key: $KEY"
```

Re-running ingestion is safe:
* unchanged files are skipped;
* a changed file at the same URI becomes a new version, and the old version's chunks are retired;
* each job ends with embedding and an incremental index build.

## Asking questions

```bash
curl -X POST localhost:8000/api/v1/query -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"query": "dhan me tana chhedak ka niyantran kaise karein?", "filters": {"states": ["Punjab"]}}'
```

The response contains:
* `status`: `answered | partial | insufficient_evidence | needs_clarification | out_of_scope | sources_only`;
* `answer_markdown`, written for farmers, with "What to do", "Safety precautions", "Applies to", "Not covered" and "Sources" sections;
* structured `points` with `citations`;
* a `citations[]` list with document id, chunk ids, `source_uri`, pages, section and excerpt;
* `notices` (fixed safety text);
* `analysis` (intent, entities, filter level used);
* `timings_ms`.

Admins can add `"include_debug": true` to get the score breakdowns.

Answers are in Hindi when the question is in Devanagari or Hinglish, or when you pass `"language": "hi"`.

## Web UI (local index)

A browser UI for asking questions against the local, Postgres-free index (`indexes/local`, built by `scripts/build_local_vector_db.bat` or `scripts/local_rag_build.py`).

```bat
scripts\run_ui.bat                                   :: opens http://127.0.0.1:8080
.python312\python.exe scripts\local_rag_server.py --port 9000 --device cpu
```

What it offers:
* **Ask:** chat-style questions in English, Hindi or Hinglish. Detected crops, pests and places are shown and, optionally, used as filters through the strict → soft → none ladder. Results come from hybrid FAISS + BM25 search with RRF, with optional cross-encoder reranking.
* **Sources:** each passage card shows the document, collection, pages, section path, and whether semantic or keyword search found it. You can open the surrounding section or the original page text with the passage highlighted.
* **AI summary (optional):** set `GEMINI_API_KEY` or `DEEPSEEK_API_KEY` in `.env` and the server writes a grounded answer with clickable `[S#]` citations. Any dose or quantity that does not appear in the cited passages is flagged. With no key, the UI shows verified passages only.
* **Library:** browse and read all indexed documents by collection.
* **Filters:** crop, state, season, collection and publication year. Settings and recent questions are saved in the browser.

Files: [`scripts/local_rag_server.py`](scripts/local_rag_server.py) (FastAPI, `/api/*`, docs at `/api/docs`) and [`ui/`](ui/) (static HTML/CSS/JS, no build step).

## Configuration

Everything is set through environment variables (`SECTION__FIELD`; see `.env.example` and `app/core/config.py`). The main groups:

| Group | Examples |
|---|---|
| `EMBEDDING__*` | `MODEL_NAME=BAAI/bge-m3`, `DIMENSION=1024`, `DEVICE=cpu` |
| `CHUNKING__*` | `CHILD_TARGET_TOKENS=350`, `CHILD_OVERLAP_TOKENS=50`, `PARENT_MAX_TOKENS=1500` |
| `INDEX__*` | `HNSW_M`, `HNSW_EF_SEARCH`, `REBUILD_TOMBSTONE_RATIO`, `KEEP_VERSIONS` |
| `RETRIEVAL__*` | `DENSE_TOP_K`, `SPARSE_TOP_K`, `RRF_K`, `DENSE_WEIGHT`, `SPARSE_WEIGHT`, `RERANK_TOP_N=10`, `FINAL_TOP_K`, `FILTER_MODE` |
| `RERANKER__*` | `PROVIDER=cross_encoder or llm or none`, weights, source reliability priors |
| `GENERATION__*` | `MIN_EVIDENCE_SCORE`, `QUERY_UNDERSTANDING_MODE=auto or llm or rules` |
| `BUDGET__*` | `DAILY_USD_LIMIT`, `MONTHLY_USD_LIMIT`, `MAX_TOKENS_PER_REQUEST` |
| `SECURITY__*` | `AUTH_ENABLED`, `API_KEY_PEPPER`, `RATE_LIMIT_PER_MINUTE`, `METRICS_REQUIRE_AUTH` |

LLM providers are defined in `config/llm_providers.yaml`: priority, model id with the date it was verified, timeouts, retries, context window, prices, daily token limits and optional task restrictions. **Fill in real prices**; with the 0.0 placeholders, USD limits cannot bind.

## Testing and quality

```bash
pytest tests/unit                                    # no DB, models or keys needed
export AGRI_RAG_TEST_DATABASE_URL=postgresql+asyncpg://agri:pw@localhost:5432/agri_rag_test
pytest                                               # unit + integration (Alembic-migrated Postgres)
AGRI_RAG_RUN_ML_TESTS=1 pytest tests/ml              # real bge-m3 / reranker smoke tests
ruff check app tests scripts && mypy app
```

Integration tests cover, among other things:
* ingestion through to the index, versioning, tombstones, duplicates;
* recovery from a corrupted index and a lost index directory;
* end-to-end answers with traceable citations;
* **a hallucinated dose being blocked**;
* provider failover, sources-only degradation, abstention without an LLM call;
* the full API surface (auth, RBAC, validation, uploads, pagination, rate limiting).

## Evaluation

```bash
python scripts/evaluate_rag.py --dataset data/eval/agri_eval_v1.jsonl            # needs validated items
python scripts/evaluate_rag.py --dataset data/eval/agri_eval_v1.jsonl --retrieval-only
```

Each item is evaluated at three points: fused retrieval, reranked, and answer.
* **Retrieval metrics:** Recall@K, Precision@K, MRR, nDCG@K.
* **Answer metrics:** citation precision, fact recall, groundedness, abstention accuracy, forbidden-content violations.
* **Cost and speed:** latency p50/p95, tokens, cost.

Each failure is attributed to **retrieval**, **reranking** or **generation**. The runner refuses items without `validated_by` unless `--allow-unvalidated` is passed (smoke tests only).

## Operations

| Task | Command |
|---|---|
| Health | `GET /api/v1/health` (`ok`, `degraded` = no index or no LLM, `unhealthy` = DB down) |
| Metrics | `GET /api/v1/metrics` (Prometheus), `GET /api/v1/metrics/summary` (admin) |
| Rebuild index | `python scripts/build_index.py --full` or `POST /api/v1/ingestion/index/rebuild` |
| Change embedding model | Set `EMBEDDING__MODEL_NAME`/`DIMENSION`, then `python scripts/build_index.py --reembed` |
| Verify index integrity | `python scripts/build_index.py --verify` |
| Backup | `scripts/backup.sh ./backups` (Postgres dump, original-file store, indexes, SHA256SUMS) |
| Restore | `pg_restore` the dump, untar the store, then untar the indexes or run `build_index.py --full` |

## Project structure

```
agri-rag/
├── app/
│   ├── api/v1/                 # routes (query, ingestion, documents, system), dependencies (auth, RBAC, rate limit)
│   ├── core/                   # config, logging, exceptions, security, prompt-injection heuristics, metrics
│   ├── domain/                 # framework-free dataclasses and enums shared by all layers
│   ├── ingestion/
│   │   ├── connectors/         # local files, allow-listed URLs
│   │   ├── parsers/            # pdf, html, tabular (csv/xlsx), text/markdown
│   │   ├── cleaners/           # normalisation, quality gate, dedup (sha256, SimHash)
│   │   ├── enrichment/         # lexicon NER, classifier, date and language, enricher
│   │   ├── chunkers/           # hierarchical recommendation-preserving chunker
│   │   ├── sources.py          # ICAR / KVK / CIBRC profiles
│   │   └── pipeline.py
│   ├── embeddings/             # EmbeddingProvider, bge-m3 provider, EmbeddingService
│   ├── retrieval/
│   │   ├── dense/ sparse/ fusion/ reranking/
│   │   ├── filters.py, index_manager.py, pipeline.py
│   ├── llm/                    # base, providers (gemini, openai-compatible), router, circuit breaker, token manager
│   ├── generation/             # prompts, query understanding, context, answer generator, safety validator
│   ├── database/               # models, repositories, session
│   ├── evaluation/             # dataset schema, metrics, stage-wise runner
│   ├── schemas/                # Pydantic API models
│   ├── services/               # query, ingestion, document services; evidence loader; composition root
│   ├── resources/agri_lexicon.json
│   └── main.py
├── config/llm_providers.yaml
├── migrations/                 # Alembic
├── scripts/                    # ingest_documents, build_index, evaluate_rag, create_api_key, backup.sh
├── tests/{unit,integration,ml,fixtures}
├── data/eval/                  # dataset README + template (no data shipped)
├── docs/                       # ARCHITECTURE, ASSUMPTIONS, SECURITY, FLOWCHART, IMPLEMENTATION_PHASES
├── docker/entrypoint.sh, Dockerfile, docker-compose.yml
└── .env.example, pyproject.toml, requirements.txt
```

Compared with the suggested layout, this adds:
* `app/domain`: shared dataclasses that keep the layers decoupled;
* `app/evaluation`;
* `app/ingestion/enrichment` and `sources.py`;
* `app/retrieval/index_manager.py`: index versioning and recovery is its own responsibility.

## Interview notes: the decisions worth explaining

1. **Why does Postgres own the vectors when FAISS does the search?** Recoverability and reproducibility. Indexes are disposable, versioned artefacts (ARCHITECTURE §8.1).
2. **Why structure-aware chunking with atomic recommendation blocks?** A dose without its crop, pest and waiting period is dangerous (ARCHITECTURE §6).
3. **Why RRF?** Rank-based fusion avoids calibrating cosine scores against BM25 scores.
4. **Why a cross-encoder rather than an LLM reranker?** Cost, latency, determinism and rate limits (ARCHITECTURE §10.1).
5. **How are hallucinated doses prevented?** Prompt contract, then claim-level verification, then removal and a notice, with abstention gates around the LLM (SECURITY §8).
6. **How does fallback routing tell retryable errors from fatal ones?** The decision table in `app/llm/router.py`.
7. **How do you tell a retrieval failure from a generation failure?** Stage-wise metrics and evaluation (ARCHITECTURE §14.2).

## Before production

Read [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md). In short:
1. Validate data licensing.
2. Add OCR.
3. Have agronomists review the lexicon.
4. Add a curated list of banned or restricted pesticides.
5. Fill in real LLM prices.
6. Build and validate the evaluation set, then tune thresholds and weights on it.
7. Put a TLS proxy in front of the API, and move rate limiting and budgets to Redis.
8. Set up alerting.
9. Have agronomists review a sample of answers before launch.
