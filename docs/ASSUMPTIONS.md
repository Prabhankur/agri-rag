# Assumptions, Limitations and Open Decisions

This file lists what the implementation **assumes** but has not verified against real data or
production traffic. Treat every item as a hypothesis to test before deployment.

## 1. Data-source assumptions

| # | Assumption | Consequence if wrong | How to validate |
|---|---|---|---|
| D1 | ICAR, KVK and CIBRC material is available as PDF, HTML, CSV/XLSX or text, and you have the right to store and process it | Legal and licensing exposure; missing connectors | Check each portal's terms of use; get written permission where needed; record `original_url` and licence in sidecar metadata |
| D2 | No crawling is done. Operators supply files or explicit allow-listed URLs | Coverage depends on operator curation | Keep a source inventory (spreadsheet of URLs and owners) |
| D3 | CIBRC registration and label-claim tables arrive as tabular files whose headers contain recognisable words (insecticide/pesticide, crop, pest, dose/dosage, waiting period) | Mis-labelled columns, though unit-bearing headers are always kept verbatim | Inspect the first ingested CIBRC file with `GET /documents/{id}/chunks`; extend `CibrcProfile._MAP` |
| D4 | KVK advisories are local; their state, district and season usually need **operator-supplied** metadata (sidecar `.meta.json` or ingestion `hints`) | Without it, geographic relevance cannot be applied (the pipeline logs a warning) | Monitor `filter_relaxations{level="none"}`; audit KVK documents with empty `states` |
| D5 | The publication date is taken only from explicit cues ("Published: …", ©) or operator hints, never from arbitrary years in the text | Many documents will have no date, so freshness falls back to a neutral 0.5 | Supply `publication_date` hints for regulatory and seasonal content |
| D6 | Documents at the same `source_uri` with new bytes are new versions of the same document | Renamed URLs create separate documents (near-duplicate detection mitigates this) | Use stable URIs; sidecar `original_url` |

## 2. Data availability and quality

* **Scanned PDFs** (image-only) are rejected with "OCR required". OCR (for example Tesseract with the `hin+eng` packs) is not implemented. Many older ICAR and KVK bulletins are scanned.
* **Legacy Hindi fonts** (Kruti Dev and similar) extract as Latin gibberish. They are detected and rejected by the quality gate; they need Unicode conversion first.
* **Multi-column PDF layouts** may interleave columns because lines are grouped by vertical position. Tables are handled by pdfplumber's table finder, which can miss borderless tables.
* The **seed lexicon** (`app/resources/agri_lexicon.json`) covers about 35 crops, 17 pests, 22 diseases, 40 pesticides, 15 fertilizers, all states and UTs, and 3 seasons. It has **no districts and no varieties**, and it must be reviewed and extended by agronomists. Recall of entity extraction, filters and safety checks is bounded by it.
* No evaluation data or source documents are shipped. Test fixtures are synthetic, with fictional product names.

## 3. Embedding-model assumptions

* `BAAI/bge-m3` is assumed to give useful Hindi, English and Hinglish retrieval for agricultural text. This is **not measured** on this domain.
* AgriParam (BharatGen) was checked on 2026-11-01. It is a generative LLM fine-tuned from Param-1-2.9B-Instruct, so it is not used as an embedder. Converting it into one (contrastive fine-tuning) or adding it as an LLM provider are open options.
* CPU inference is assumed acceptable for pilot traffic. Latency has not been measured here, because the models could not be downloaded in the build environment. `tests/ml/test_models.py` runs once models are available.
* The token counter is a heuristic. Chunk sizes are targets, not exact limits.

## 4. Retrieval assumptions

* Default parameters come from common practice and are **not tuned**:
  - HNSW `M=32`, `efC=200`, `efS=128`;
  - BM25 `k1=1.2`, `b=0.75`;
  - RRF `k=60` with equal weights;
  - top-50 per retriever, 10 reranked, 5 final.
* Tune them on your evaluation set.
* Reranker weights and source-reliability priors (CIBRC 1.0 > ICAR 0.95 > KVK 0.85) are **policy choices, not measurements**.
* `GENERATION__MIN_EVIDENCE_SCORE=0.25` is an uncalibrated threshold on the cross-encoder sigmoid score. Calibrate it on answerable vs unanswerable evaluation items.
* Filtering is at state level only; there is no district-level geography.
* bm25s cannot update incrementally, so the sparse index is rebuilt on each version. This is fine for batch ingestion of up to roughly 10^6 chunks.

## 5. LLM provider assumptions (verified 2026-11-01; re-verify before deployment)

| Provider | Identifier used | Source | Notes |
|---|---|---|---|
| Google Gemini | `gemini-3.1-flash-lite` | ai.google.dev model page (listed as "Stable") | 1,048,576 input / 65,536 output tokens; structured JSON output supported |
| DeepSeek | `deepseek-flash` at `https://api.deepseek.com` | api-docs.deepseek.com | Docs say older names such as `deepseek-v4-flash` are still accepted but served by the new model. A third-party guide says `deepseek-chat` was retired, which official docs do not confirm. Context window in YAML is a placeholder |
| Qwen (Alibaba Model Studio) | `qwen-plus` | Model Studio OpenAI-compatibility page | Endpoint is **workspace-specific** and keys are **region-bound**; disabled until `base_url` is set |
| OpenAI | *not set* | — | Fill in a model id from your account; uses `max_completion_tokens` |

* **Prices in `llm_providers.yaml` are 0.0 placeholders.** Until real prices are entered, the USD spending limits cannot bind; per-provider token limits still apply. A warning is logged at startup.
* Providers are assumed to honour JSON mode. The answer parser tolerates code fences and retries once at temperature 0.
* Gemini "thinking" tokens are counted as output tokens for cost purposes.

## 6. Infrastructure assumptions

* Single host for the pilot: PostgreSQL 16 and one API container with one uvicorn worker. The index is held in memory (about 4.4 KB per chunk at 1024 dimensions).
* In-process background ingestion: one job at a time per process. Jobs interrupted by a restart are marked failed and can be re-run idempotently.
* The rate limiter and budget counters are per process. With multiple replicas, use Redis or an API gateway.
* A TLS-terminating reverse proxy sits in front of the API. The API itself listens on plain HTTP and is bound to localhost in compose.

## 7. Known limitations

1. The safety validator cannot catch numbers written as words ("two sprays"), units converted without numbers, or chemical names transliterated into Devanagari. The prompt requires Latin-script chemical names, but this is a residual risk.
2. There is no list of banned or restricted pesticides. A claim citing an outdated CIBRC table could be outdated; dates and notices mitigate but do not eliminate this.
3. No conversation memory: each query is independent.
4. Hindi answer quality depends on the LLM and is not evaluated.
5. No OCR, no audio or voice, no image (crop photo) diagnosis.
6. An HTML page without semantic headings becomes a single section.
7. Near-duplicate detection compares only within the same source and loads all candidate simhashes. A banding or LSH index is needed beyond about 10^5 documents per source.
8. The LLM reranker and the `none` reranker exist but are not the recommended production paths.

## 8. Decisions requiring future validation

| Decision | Validate by |
|---|---|
| bge-m3 vs alternatives (multilingual-e5-large, a fine-tuned domain embedder) | Retrieval recall@10 and nDCG@10 on the validated evaluation set, by language slice |
| Chunk sizes (350/512/1500) and overlap (50) | Retrieval metrics plus answer fact-recall across sizes |
| Dense/sparse RRF weights | Grid search on the evaluation set; inspect Hinglish and chemical-name slices separately |
| Evidence threshold and reranker weights | ROC on answerable vs `must_abstain` items |
| `auto` vs `llm` vs `rules` query understanding | Recall difference vs added latency and cost |
| Primary LLM choice | Faithfulness (safety removals per answer), citation precision, cost per query, by language |
| Whether to add pgvector or a vector DB | Corpus growth, replica count, operational burden |
| Retention period for `query_logs` and `llm_usage` | Privacy review (DPDP Act 2023 obligations) |
