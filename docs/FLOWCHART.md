# Agri-RAG Flowcharts

All diagrams are Mermaid and match the code paths named in each caption.

## 1. Complete system architecture

```mermaid
flowchart LR
    subgraph Clients
        U[Farmer app / Advisory portal]
        OP[Operator / Ingestion scripts]
    end

    subgraph API["FastAPI (app/api/v1)"]
        MW[Middleware: request id, security headers, metrics]
        AUTH[API-key auth + RBAC + rate limit]
        RQ[/POST /query/]
        RI[/POST /ingestion, /upload, GET /status/]
        RD[/GET /documents/]
        RS[/GET /health, /metrics/]
    end

    subgraph Services["Service layer (app/services)"]
        QS[QueryService]
        IS[IngestionService]
        DS[DocumentService]
    end

    subgraph Ingestion["Ingestion (app/ingestion)"]
        CONN[Connectors: local / URL list / upload]
        PARSE[Parsers: PDF, HTML, CSV/XLSX, TXT/MD]
        CLEAN[Normalise, quality gate, dedup]
        ENR[Enrich: lexicon entities, doc type, date, geo]
        CHUNK[Hierarchical chunker]
    end

    subgraph Retrieval["Retrieval (app/retrieval)"]
        EMB[bge-m3 embedder]
        FAISS[(FAISS HNSW index)]
        BM25[(BM25 index)]
        RRF[Weighted RRF + filters]
        RR[Cross-encoder + metadata reranker]
        IM[IndexManager: versions, checksums, recovery]
    end

    subgraph LLM["LLM layer (app/llm, app/generation)"]
        QU[Stage 1: query understanding]
        GEN[Stage 3: answer generation]
        SAFE[Safety validator]
        ROUTER[Router: priority, retry, breaker, budget]
        G[Gemini 3.1 Flash-Lite]
        D[DeepSeek]
        Q[Qwen]
        O[OpenAI GPT]
    end

    PG[(PostgreSQL: documents, chunks, vectors, jobs, keys, logs)]
    STORE[(Raw file store)]
    PROM[(Prometheus)]

    U --> MW --> AUTH
    OP --> MW
    AUTH --> RQ & RI & RD & RS
    RQ --> QS
    RI --> IS
    RD --> DS
    RS --> PROM
    QS --> QU --> ROUTER
    QS --> EMB --> FAISS
    QS --> BM25
    FAISS & BM25 --> RRF --> RR
    QS --> GEN --> ROUTER
    GEN --> SAFE
    ROUTER --> G & D & Q & O
    IS --> CONN --> PARSE --> CLEAN --> ENR --> CHUNK --> PG
    CHUNK -.original file.-> STORE
    IS --> EMB
    IS --> IM
    IM --> FAISS & BM25
    IM <--> PG
    QS --> PG
    DS --> PG
```

## 2. Document ingestion pipeline

`app/ingestion/pipeline.py`, `app/services/ingestion_service.py`

```mermaid
flowchart TD
    A[Job created: source + connector + params] --> B[Connector yields RawDocument or FetchFailure]
    B -->|FetchFailure| F1[Record failed event]
    B --> C{validate_file: extension, size, magic bytes}
    C -->|invalid| F1
    C --> D[sha256 of bytes]
    D --> E{Current doc at same URI with same hash?}
    E -->|yes| U1[Outcome: unchanged]
    E -->|no| G{Same bytes under another URI?}
    G -->|yes| U2[Outcome: duplicate]
    G -->|no| H[Parse in worker thread]
    H --> I{Quality gate: length, garbage ratio, legacy font, encoding}
    I -->|fail| F1
    I --> J{Same normalised text, or SimHash near-duplicate in source?}
    J -->|yes| U2
    J -->|no| K[Enrich: doc type, entities, states, seasons, date, language]
    K --> L[Source profile refine: ICAR / KVK / CIBRC rules]
    L --> M[Hierarchical chunking: parents + children]
    M --> N[Store original file content-addressed]
    N --> O[(One transaction: insert document version, supersede old version, deactivate old chunks, insert chunks)]
    O --> P[Outcome: ingested / new_version]
    P --> Q[Embed pending child chunks in batches]
    Q --> R[(Upsert vectors in chunk_embeddings + mark embedded)]
    R --> S[IndexManager.build incremental]
    S --> T[Job finished: succeeded / partially_failed / failed + stats]
```

## 3. Query processing pipeline

`app/services/query_service.py`

```mermaid
flowchart TD
    Q0[POST /api/v1/query] --> Q1[Validate + sanitise input, auth, rate limit]
    Q1 --> Q2[Hot-reload index if another process activated a new version]
    Q2 --> S1[Stage 1: QueryUnderstanding]
    S1 --> G1{Out of scope?}
    G1 -->|yes| R1[Return out-of-scope message]
    G1 -->|no| G2{Chemical question with no crop and no target pest?}
    G2 -->|yes| R2[Return clarification question]
    G2 -->|no| S2[Stage 2: hybrid retrieval]
    S2 --> H1[Hydrate top-10 candidates from Postgres, re-check is_active]
    H1 --> H2[Composite rerank, keep top-k]
    H2 --> G3{Best relevance >= min_evidence_score?}
    G3 -->|no| R3[Abstain: insufficient evidence, no LLM call]
    G3 -->|yes| S3[Stage 3: grounded generation]
    S3 --> G4{LLM available within budget?}
    G4 -->|no| R4[Sources only: verified excerpts, no synthesis]
    G4 -->|yes| V[Safety validation per claim]
    V --> R5[Rendered answer + citations + notices]
    R1 & R2 & R3 & R4 & R5 --> LOG[(query_logs row + Prometheus metrics)]
```

## 4. Three-stage LLM workflow

```mermaid
sequenceDiagram
    autonumber
    participant API as QueryService
    participant QU as Stage 1 QueryUnderstanding
    participant LEX as Lexicon (deterministic)
    participant R as LLMRouter
    participant RET as Stage 2 Retriever + Reranker
    participant GEN as Stage 3 AnswerGenerator
    participant SAFE as SafetyValidator

    API->>QU: original query
    QU->>LEX: entities, intent, filters, expansion
    alt auto mode and the rules result is weak, or llm mode
        QU->>R: JSON-schema prompt (task=query_understanding)
        R-->>QU: intent, entities, search_query_en, keywords
        QU->>QU: drop entities not attested in the query, reject numbers/chemicals not in the query
    end
    QU-->>API: QueryAnalysis (original query preserved)
    API->>RET: dense_query, sparse_query, filters
    RET-->>API: top-k EvidenceChunks with score breakdown
    API->>GEN: analysis + evidence
    GEN->>GEN: group by parent, fence sources, exclude injection suspects
    GEN->>R: grounded JSON prompt (task=answer_generation)
    R-->>GEN: {status, summary, points[], citations}
    GEN->>SAFE: validate each claim against its cited sources
    SAFE-->>GEN: kept points, removed claims, safety actions
    GEN-->>API: markdown + structured answer + citations + notices
```

## 5. Hybrid retrieval and RRF

`app/retrieval/pipeline.py`, `app/retrieval/fusion/rrf.py`

```mermaid
flowchart TD
    A[QueryAnalysis] --> B[embed dense_query with bge-m3]
    A --> C[AgriTokenizer on sparse_query plus lexicon expansion]
    A --> F0{Filters present?}
    F0 -->|yes| F1[Level strict: crop, state, season must match]
    F0 -->|no| F3
    F1 --> X{Fewer than 3 results?}
    X -->|yes| F2[Level soft: untagged chunks also pass]
    F2 --> Y{Fewer than 3 results?}
    Y -->|yes| F3[Level none: no metadata filter]
    X -->|no| S
    Y -->|no| S
    F3 --> S
    S[Search with allowed ids] --> D1[FAISS HNSW: IDSelector or exact scan of small sets, top 50]
    S --> D2[BM25 with mask, top 50]
    B --> D1
    C --> D2
    D1 --> R["RRF: score = sum of w_r / (k + rank_r), k = 60"]
    D2 --> R
    R --> DV[Diversify: at most 2 chunks per parent section]
    DV --> P[Candidate pool of 30, of which the top 10 go to the reranker]
```

## 6. Multi-LLM fallback routing

`app/llm/router.py`

```mermaid
flowchart TD
    A[LLMRequest with task] --> B[Providers for this task, sorted by priority]
    B --> C{Next provider?}
    C -->|none left| Z[AllProvidersFailedError → sources-only answer]
    C --> D{Fits context window?}
    D -->|no| C
    D --> E{Budget check}
    E -->|global limit hit| ZB[BudgetExceededError → sources-only answer]
    E -->|provider quota or token limit| C
    E --> F{Circuit breaker allows?}
    F -->|open| C
    F --> G[Call provider adapter]
    G -->|success| OK[Record tokens and cost, close breaker, return]
    G -->|transient: 429, timeout, 5xx, network| H{Retries left?}
    H -->|yes| I[Exponential backoff with jitter, honour Retry-After] --> G
    H -->|no| C
    G -->|quota or balance exhausted| J[Mark provider exhausted until next UTC day] --> C
    G -->|auth, permission, unknown model| K[Trip breaker] --> C
    G -->|context length exceeded| L[Require a larger context window] --> C
    G -->|content blocked| C
    G -->|other invalid request| X[Raise: our bug, do not fall back]
```

## 7. Error-handling workflow

```mermaid
flowchart TD
    E0[Exception raised] --> E1{Type}
    E1 -->|RequestValidationError| V[422 validation_failed, no input values echoed]
    E1 -->|AuthenticationError| A1[401 unauthenticated]
    E1 -->|AuthorizationError| A2[403 forbidden]
    E1 -->|RateLimitExceededError| A3[429 with Retry-After]
    E1 -->|NotFoundError| A4[404]
    E1 -->|UnsupportedDocumentError| A5[415]
    E1 -->|IndexNotReadyError| A6[503 index_not_ready]
    E1 -->|LLM errors inside QueryService| L1[Degrade: rules-only Stage 1, or sources-only Stage 3]
    E1 -->|Ingestion error for one document| I1[Record failed event, continue job]
    E1 -->|Index build failure| I2[Mark version FAILED, keep serving previous version]
    E1 -->|Corrupt index at startup| I3[Try older READY versions, else full rebuild from Postgres]
    E1 -->|Process crash during job| I4[At startup, RUNNING jobs marked failed; re-run is idempotent]
    E1 -->|Unhandled| U[500 internal_error, generic message, full trace in logs with request_id]
    V & A1 & A2 & A3 & A4 & A5 & A6 & U --> R["JSON error envelope: {error: {code, message, request_id, details}}"]
```
