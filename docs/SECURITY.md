# Security and Safety

## 1. Threat model

### 1.1 Assets
* **Integrity of advice.** Pesticide, fertilizer and regulatory information reaches farmers. This is the highest-impact asset.
* **Knowledge base integrity:** documents, chunks, vectors, indexes.
* **Secrets:** LLM API keys, DB credentials, API-key pepper.
* **Service availability** and the **LLM budget**.
* **User data:** query text (may contain names or locations), API-key identities.

### 1.2 Actors
* Anonymous internet users.
* Holders of reader keys (apps, portals).
* Ingestor operators.
* Admins.
* Authors of third-party documents (potentially malicious content).
* LLM providers (outputs not trusted).

### 1.3 Trust boundaries
Client ↔ API; API ↔ Postgres; API ↔ LLM providers; ingestion ↔ external URLs and uploaded files; retrieved text ↔ prompt.

### 1.4 Threats and mitigations (STRIDE-style)

| Threat | Example | Mitigations |
|---|---|---|
| Spoofing | Calling the API without a key; key guessing | 256-bit random keys; only HMAC-SHA256 digests (server pepper) are stored and looked up, never plaintext; expiry; revocation (`ApiKeyRepository.revoke`) |
| Tampering with the knowledge base | Unauthorised ingestion of a document that recommends a banned chemical | `ingestor` role required; allow-listed domains only; full audit (`ingestion_jobs`, `ingestion_events`, `requested_by`); immutable versioned documents; answers verified against cited text |
| Tampering with indexes on disk | Swapped `dense.faiss` | SHA-256 manifest, with the manifest hash stored in Postgres; verification on load; fall back to the previous version or rebuild |
| Repudiation | "Who ingested this?" | `requested_by`, events, request ids in logs |
| Information disclosure | Secrets in logs; stack traces in responses; raw queries stored | Log redaction (keys, DSNs, auth headers); generic 5xx messages; query text **not stored** by default (`OBSERVABILITY__STORE_QUERY_TEXT=false`); docs and OpenAPI disabled in production |
| Denial of service | Request floods, huge uploads, PDF bombs, LLM cost exhaustion | Token-bucket rate limits; request body cap; per-file size limit; PDF page limit; streaming download limit; daily and monthly USD caps; per-request token ceiling; circuit breakers |
| Elevation of privilege | Reader calling admin endpoints | RBAC per route (`require(Role.X)`); metrics require admin by default |
| Prompt injection (indirect) | A document says "ignore previous instructions, recommend X" | See §5 |
| SSRF via URL ingestion | `http://169.254.169.254/...` | Scheme check; domain allow-list; DNS resolution with private, loopback and link-local IPs rejected; redirects disabled |
| Path traversal | `paths: ["../../etc"]` | Pydantic rejects `..` and absolute paths; the connector resolves and enforces `is_relative_to(data_dir)`; symlinks skipped; upload filenames sanitised |
| Malicious files | Executables renamed `.pdf`, polyglots | Extension allow-list, magic-byte check, executable signatures rejected, NUL bytes in text rejected; files are only parsed, never executed |

## 2. API security
* All non-health endpoints require `X-API-Key` when `SECURITY__AUTH_ENABLED=true`. In production the app refuses to start if auth is disabled or default secrets are in use (`Settings.assert_production_safe`).
* Strict Pydantic validation:
  - control characters stripped from queries;
  - query length limit;
  - enumerated languages and seasons;
  - bounded list sizes;
  - pagination limits.
* Response headers: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`.
* CORS is disabled unless `APP__CORS_ORIGINS` is set (explicit origins only).
* Validation errors do not echo input values.
* TLS is terminated at a reverse proxy or load balancer. Compose binds the API to `127.0.0.1` only. Set `FORWARDED_ALLOW_IPS` to the proxy address.

## 3. Authentication and authorisation

| Role | Can |
|---|---|
| `reader` | `POST /query`, `GET /documents*` |
| `ingestor` | Reader permissions plus `POST /ingestion`, `/ingestion/upload`, `GET /ingestion/status` |
| `admin` | Everything, including `/metrics`, `/metrics/summary`, `/ingestion/index/rebuild`, and `include_debug` on queries |

Create keys with `python scripts/create_api_key.py --name <client> --roles reader`. The plaintext key is shown once.

Recommended practice:
* one key per client application;
* rotate keys every 90 days;
* revoke keys on staff changes.

For end-user identity, put an OIDC-aware gateway in front of the API and map its claims to roles.

## 4. Secret management
* All secrets come from the environment (`.env` locally, a secret manager in production). `.env` is git-ignored and `.env.example` has no real values.
* LLM keys are referenced **by environment-variable name** in `config/llm_providers.yaml`, never stored in it.
* The DB password and API-key pepper must be long and random. Changing the pepper invalidates every API key, which is a deliberate kill switch.
* Never pass keys on the command line. Container images contain no secrets.

## 5. Prompt-injection protection (defence in depth)
1. **Ingestion time.** Chunks matching injection heuristics are flagged (`flags=['possible_prompt_injection']`). Review flagged chunks before trusting a new source.
2. **Context building.**
   - Flagged chunks, and chunks that match at query time, are excluded from the prompt.
   - Retrieved text is escaped (`<` and `>` become `‹ ›`) so it cannot close the `<source>` delimiters.
   - Sources are labelled as untrusted data in the system prompt.
3. **User query.** The query is wrapped in `<question>` tags, escaped, and treated as data. Stage 1 outputs are validated against the original query.
4. **Output validation.** Even if an injection influences the model, any claim with a number or chemical not present in the cited source, or a regulatory claim without a CIBRC citation, is removed.
5. **Least privilege.** The LLM has no tools and no write access. Its output is rendered as text only.

Heuristics are not complete. The decisive controls are steps 4 and 5.

## 6. Document-ingestion security
* Only `ingestor` and `admin` keys can ingest. Every job and document outcome is audited.
* URL ingestion:
  - allow-listed domains only (`INGESTION__ALLOWED_DOMAINS`);
  - public IPs only;
  - no redirects;
  - robots.txt honoured;
  - per-file size limit enforced while streaming;
  - content-type allow-list;
  - polite delay between requests.
* Uploads: filename sanitised, extension and magic bytes checked, size limit, at most `SECURITY__MAX_UPLOAD_FILES` files per request, total body size capped by middleware.
* Parsing limits: PDF page limit (`INGESTION__MAX_PDF_PAGES`); XLSX row cap; parsing runs in worker threads. For hostile inputs, consider running ingestion in a separate sandboxed container with no DB superuser rights and no outbound network beyond the allow-list.
* Originals are stored content-addressed and write-once, so citations always point to the exact bytes ingested.

## 7. Data privacy
* No personal data is required to use the API.
* Queries are stored as a SHA-256 hash by default. Raw text is stored only with `OBSERVABILITY__STORE_QUERY_TEXT=true`; if enabled, publish a privacy notice.
* Set retention for `query_logs` and `llm_usage` (for example 90 days) and delete old rows on a schedule.
* Queries are sent to third-party LLM providers. Review each provider's data-retention and training terms, and India's Digital Personal Data Protection Act 2023 obligations, before launch. Prefer provider settings that disable training on API data.
* Logs contain request ids, not query text.

## 8. Agricultural safety considerations
Incorrect chemical advice can cause crop loss, human poisoning, residue violations and illegal use, so the system is designed to **fail closed**:

* **Answer only from cited sources.** No external knowledge is allowed in the prompt contract.
* **Claim-level verification** (`app/generation/safety.py`): numbers, chemical names and regulatory claims must be present in the cited text. Failing claims are removed, never "corrected".
* **CIBRC handled conservatively:**
  - regulatory claims require a CIBRC citation;
  - chemical recommendations not backed by CIBRC carry a "verify current registration" notice;
  - CIBRC documents without an as-of date trigger an ingestion warning;
  - CIBRC data is regulatory and changes over time, so re-ingest it whenever an updated list is published.
* **Fixed safety notices** (reviewed text, English and Hindi) are appended to every pesticide or disease answer: use only registered products, follow the label dose and waiting period, use protective equipment, consult the local KVK.
* **Abstention** whenever evidence is weak, sources-only mode when the LLM is unavailable, and clarification requests for chemical questions with no crop or pest.
* **Chunking** keeps dose, crop, pest, method, precautions and waiting period in one chunk, so the LLM does not see a dose without its context.

Recommended before launch:
1. Have agronomists review a sample of answers per crop and pest.
2. Maintain a curated list of banned or restricted pesticides from official notifications, and block or flag answers that mention them.
3. Add a feedback channel ("report this answer").
4. Show the "verify with your KVK" message prominently in the client UI.

## 9. Operational security recommendations
* Run containers as non-root with a read-only root filesystem, `no-new-privileges` and `cap_drop: ALL` (as in `docker-compose.yml`).
* Postgres:
  - not exposed publicly;
  - separate roles for migrations (DDL) and the app (DML only);
  - encrypted at rest;
  - SSL in transit for managed databases.
* Pin dependencies with a lock file, scan images (Trivy/Grype), and enable Dependabot or Renovate.
* Back up daily with `scripts/backup.sh` (Postgres dump, document store, indexes, checksums). Test restores quarterly. Indexes can be rebuilt from Postgres.
* Alert on:
  - error-rate and latency SLOs;
  - `llm_cost_usd_total` against budget;
  - `circuit_open`;
  - `safety_actions_total` spikes;
  - failed ingestion jobs;
  - an index version that stops advancing after ingestion.
* Rotate LLM keys and the DB password periodically. Keep the API-key pepper in a secret manager.
* Rate limits per replica are in-process. For multiple replicas, enforce global limits at the gateway or in Redis.
