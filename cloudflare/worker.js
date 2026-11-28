/**
 * Agri-RAG Cloudflare Worker (100% Free Plan: Workers + D1 FTS5 + Workers AI)
 *
 * Serves the exact same UI and /api/* contract as scripts/local_rag_server.py:
 *   GET  /                          -> ui/index.html (from D1 ui_assets)
 *   GET  /static/styles.css         -> ui/styles.css (from D1 ui_assets)
 *   GET  /static/app.js             -> ui/app.js     (from D1 ui_assets)
 *   GET  /api/info                  -> corpus stats, lexicon vocabulary, Workers AI status
 *   POST /api/query                 -> lexicon NER -> D1 FTS5 BM25 -> strict/soft/none ladder
 *                                      -> diversity cap -> Workers AI bge-reranker-base hybrid RRF
 *   POST /api/answer                -> Workers AI grounded answer with [S#] citations + dose/chemical check
 *   GET  /api/documents             -> all 159 indexed documents
 *   GET  /api/chunks/:id            -> chunk details + sibling parent section text
 *   GET  /api/documents/:id/pages   -> reconstructed page text from D1 chunks
 */

const PRIMARY_LLM = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";
const FALLBACK_LLM = "@cf/meta/llama-3.1-8b-instruct-fast";
const RERANK_MODEL = "@cf/baai/bge-reranker-base";

const ENTITY_FIELDS = ["crops", "pests", "diseases", "pesticides", "fertilizers", "locations", "seasons"];
const MIN_HITS = 3;

const SYSTEM_PROMPT = `You are an Indian agricultural extension assistant. Answer ONLY from the numbered sources provided. Rules:
1. Cite every factual sentence with its source tag, e.g. [S1] or [S2][S3].
2. Never invent doses, chemical names, product names, intervals or registration numbers. Copy quantities exactly as written in the sources.
3. If the sources do not contain an answer, reply exactly: INSUFFICIENT_EVIDENCE
4. Format in Markdown: a one or two sentence summary first, then a '### What to do' list, then '### Safety precautions' if relevant, then '### Not covered by the sources' if parts of the question are unanswered.
5. Keep it practical and short, written for a farmer.`;

// Immutable read-only strings / compiled regexes loaded once per Worker isolate (no request I/O stored)
const ASSET_CACHE = new Map();
let COMPILED_LEX = null;

async function getAsset(env, key) {
  if (ASSET_CACHE.has(key)) return ASSET_CACHE.get(key);
  const row = await env.DB.prepare("SELECT content_type, body FROM ui_assets WHERE key = ?").bind(key).first();
  if (!row) return null;
  const entry = { contentType: String(row.content_type), body: String(row.body) };
  ASSET_CACHE.set(key, entry);
  return entry;
}

async function getLexicon(env) {
  if (COMPILED_LEX) return COMPILED_LEX;
  const asset = await getAsset(env, "lexicon.json");
  COMPILED_LEX = compileLexicon(asset ? JSON.parse(asset.body) : {});
  return COMPILED_LEX;
}

// ------------------------------------------------------------------ Lexicon (compiled once at module load, immutable)
function normMatch(s) {
  return String(s || "")
    .normalize("NFC")
    .toLowerCase()
    .replace(/[\u200c\u200d]/g, "")
    .replace(/[\s\-_/]+/g, " ");
}

function escRegex(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function compileLexicon(raw) {
  const LEFT = "(?<![0-9A-Za-z\\u0900-\\u097F_])";
  const RIGHT = "(?![0-9A-Za-z\\u0900-\\u097F_])";
  const matchers = {};
  const csMatchers = {};
  const canonical = {};
  const aliasesOf = {};

  for (const field of ENTITY_FIELDS) {
    const map = {};
    const aOf = {};
    const entries = raw[field] || {};
    for (const [canonRaw, aliases] of Object.entries(entries)) {
      const canon = canonRaw.normalize("NFC").trim().toLowerCase();
      map[normMatch(canonRaw)] = canon;
      aOf[canon] = [];
      for (const alias of aliases || []) {
        map[normMatch(alias)] = canon;
        aOf[canon].push(alias);
      }
    }
    canonical[field] = Object.keys(aOf).sort();
    aliasesOf[field] = aOf;
    const alts = Object.keys(map).sort((a, b) => b.length - a.length);
    if (alts.length) {
      const body = alts.map((a) => escRegex(a).replace(/\\ /g, "[\\s\\-_/]+")).join("|");
      matchers[field] = { re: new RegExp(`${LEFT}(?:${body})${RIGHT}`, "g"), map };
    }
    const cs = (raw.case_sensitive_aliases || {})[field] || {};
    const csKeys = Object.keys(cs).sort((a, b) => b.length - a.length);
    if (csKeys.length) {
      const csMap = {};
      for (const k of csKeys) csMap[k] = cs[k].normalize("NFC").trim().toLowerCase();
      const body = csKeys.map((a) => escRegex(a).replace(/\\ /g, "[\\s\\-_/]+")).join("|");
      csMatchers[field] = { re: new RegExp(`${LEFT}(?:${body})${RIGHT}`, "g"), map: csMap };
    }
  }
  return { matchers, csMatchers, canonical, aliasesOf };
}

function extractEntities(lex, text) {
  const norm = normMatch(text);
  const nfc = String(text || "").normalize("NFC");
  const out = {};
  for (const field of ENTITY_FIELDS) {
    const set = new Set();
    const m = lex.matchers[field];
    if (m) {
      m.re.lastIndex = 0;
      let hit;
      while ((hit = m.re.exec(norm)) !== null) {
        const c = m.map[normMatch(hit[0])];
        if (c) set.add(c);
      }
    }
    const cs = lex.csMatchers[field];
    if (cs) {
      cs.re.lastIndex = 0;
      let hit;
      while ((hit = cs.re.exec(nfc)) !== null) {
        const c = cs.map[hit[0]];
        if (c) set.add(c);
      }
    }
    out[field] = [...set].sort();
  }
  return out;
}

function canonicalize(lex, field, value) {
  const m = lex.matchers[field];
  if (!m) return String(value || "").trim().toLowerCase();
  const key = normMatch(value).trim();
  return m.map[key] || key;
}

// ------------------------------------------------------------------ Language & Safety
const DEVANAGARI_RE = /[\u0900-\u097F]/;
const ROMAN_HINDI_RE = /\b(kya|kaise|kab|kitna|kitni|kaun|konsa|kis|mein|me|ka|ki|ke|ko|hai|hain|karein|karen|dalna|daalna|dalein|chhidkav|chidkav|kheti|fasal|khad|beej|rog|keet|upay|dawai|dawa|ped|phal|samasya)\b/gi;
const QUANTITY_RE = /(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*(%|ml|mL|l\b|lit|litre|liter|g\b|gm|gram|kg|q\b|qtl|quintal|t\b|tonne|ppm|ha\b|hectare|acre|days?|weeks?|cm|mm)/gi;

function detectQueryLanguage(text) {
  if (DEVANAGARI_RE.test(text)) return "hi";
  const words = text.match(/[A-Za-z]+/g) || [];
  const hits = text.match(ROMAN_HINDI_RE) || [];
  if (words.length && hits.length / words.length >= 0.2) return "hi";
  return "en";
}

function digitsToAscii(s) {
  return String(s || "").replace(/[\u0966-\u096F]/g, (ch) => String(ch.charCodeAt(0) - 0x0966));
}

function normNum(s) {
  return s.replace(/\s+/g, "").replace(/,/g, ".").replace(/–/g, "-").toLowerCase();
}

function unverifiedQuantities(answer, rows) {
  const src = digitsToAscii(rows.map((r) => r.text).join(" "));
  const ans = digitsToAscii(answer);
  const srcNums = new Set((src.match(/\d+(?:[.,]\d+)?/g) || []).map(normNum));
  const flagged = [];
  QUANTITY_RE.lastIndex = 0;
  let m;
  while ((m = QUANTITY_RE.exec(ans)) !== null) {
    const nums = m[1].match(/\d+(?:[.,]\d+)?/g) || [];
    if (nums.some((n) => !srcNums.has(normNum(n)))) {
      const q = m[0].trim();
      if (!flagged.includes(q)) flagged.push(q);
    }
  }
  return flagged;
}

// ------------------------------------------------------------------ Helpers
const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "get",
  "have", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "should", "tell", "that",
  "the", "their", "this", "to", "use", "using", "what", "when", "where", "which", "who", "why",
  "with", "would", "you", "your", "best", "way", "ways", "please", "about", "into",
  "kya", "kaise", "kab", "kaun", "kis", "mein", "ka", "ki", "ke", "ko", "hai", "hain", "karein",
  "karen", "upay", "samasya", "batao", "bataiye",
]);

function jsonList(v) {
  if (Array.isArray(v)) return v;
  try {
    const arr = JSON.parse(v || "[]");
    return Array.isArray(arr) ? arr.map(String) : [];
  } catch {
    return [];
  }
}

function jsonResp(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Content-Type-Options": "nosniff",
      ...extraHeaders,
    },
  });
}

function errorResp(status, detail) {
  return jsonResp({ detail }, status);
}

function pagesStr(r) {
  if (r.page_start == null) return "page n/a";
  if (r.page_start === r.page_end) return `page ${r.page_start}`;
  return `pages ${r.page_start}-${r.page_end}`;
}

function tokenizeQuery(text) {
  const words = String(text || "")
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, " ")
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !STOP_WORDS.has(w));
  return [...new Set(words)];
}

function buildFtsQueries(lex, rawQuery, entities, translatedTerms) {
  const entityTerms = [];
  for (const field of ENTITY_FIELDS) {
    for (const c of entities[field] || []) {
      entityTerms.push(...tokenizeQuery(c));
      // Add English aliases only (corpus is mostly English ICAR publications)
      for (const a of (lex.aliasesOf[field]?.[c] || []).slice(0, 2)) {
        if (/^[a-z0-9\s\-]+$/i.test(a)) entityTerms.push(...tokenizeQuery(a));
      }
    }
  }
  const baseTokens = tokenizeQuery(rawQuery);
  const extraTokens = tokenizeQuery(translatedTerms || "");
  const all = [...new Set([...entityTerms, ...baseTokens, ...extraTokens])].slice(0, 14);
  if (!all.length) return [];

  const qList = [];
  // Strict/focused query: require core tokens (up to 4 most specific terms)
  const core = [...new Set([...tokenizeQuery(Object.values(entities).flat().join(" ")), ...baseTokens, ...extraTokens])].slice(0, 4);
  if (core.length >= 2) {
    qList.push(core.map((t) => `"${t}"`).join(" AND "));
  }
  // Broad OR query across all expanded tokens (ranked by BM25 term overlap)
  qList.push(all.map((t) => `"${t}"`).join(" OR "));
  return [...new Set(qList)];
}

function matchesFilter(row, flt, mode) {
  const check = (wanted, have) => {
    if (!wanted.length) return true;
    if (!have.length) return mode === "soft";
    return wanted.some((w) => have.includes(w));
  };
  return (
    check(flt.crops, row.crops) &&
    check(flt.states, row.states) &&
    check(flt.seasons, row.seasons)
  );
}

function diversify(rows, cap = 2) {
  const counts = new Map();
  const out = [];
  for (const r of rows) {
    const key = r.parent_id != null ? r.parent_id : -r.chunk_id;
    const c = counts.get(key) || 0;
    if (c >= cap) continue;
    counts.set(key, c + 1);
    out.push(r);
  }
  return out;
}

// ------------------------------------------------------------------ Workers AI helpers
async function translateToEnglishKeywords(env, query) {
  try {
    const res = await env.AI.run(FALLBACK_LLM, {
      messages: [
        {
          role: "system",
          content: "Extract 4 to 8 English agricultural search keywords for the user's Hindi/Hinglish farming question. Return ONLY space-separated English keywords, no punctuation or explanation.",
        },
        { role: "user", content: query },
      ],
      max_tokens: 40,
      temperature: 0.0,
    });
    return String(res?.response || res?.choices?.[0]?.message?.content || "").trim();
  } catch {
    return "";
  }
}

async function runReranker(env, query, candidates) {
  if (!candidates.length) return null;
  try {
    const contexts = candidates.map((r) => {
      const head = r.heading_path.filter((h) => !/^Page \d+$/.test(h)).join(" > ");
      const snippet = `${r.title}${head ? ` - ${head}` : ""}\n${r.text}`.slice(0, 1200);
      return { text: snippet };
    });
    const res = await env.AI.run(RERANK_MODEL, { query, contexts });
    const list = res?.response;
    if (!Array.isArray(list) || !list.length) return null;
    const scoreByIdx = new Map();
    for (const item of list) {
      if (typeof item.id === "number" && typeof item.score === "number") {
        scoreByIdx.set(item.id, item.score);
      }
    }
    return scoreByIdx;
  } catch {
    return null;
  }
}

async function runGroundedLLM(env, system, user) {
  for (const model of [PRIMARY_LLM, FALLBACK_LLM]) {
    try {
      const res = await env.AI.run(model, {
        messages: [
          { role: "system", content: system },
          { role: "user", content: user },
        ],
        max_tokens: 1024,
        temperature: 0.1,
      });
      const text = String(res?.response || res?.choices?.[0]?.message?.content || "").trim();
      if (text) return { text, model };
    } catch {
      // try fallback
    }
  }
  throw new Error("Workers AI could not generate a response right now.");
}

// ------------------------------------------------------------------ Route handlers
async function handleInfo(env) {
  const [lex, collRes] = await Promise.all([
    getLexicon(env),
    env.DB.prepare(
      "SELECT collection, COUNT(*) AS docs, SUM(chunk_count) AS chunks FROM documents GROUP BY collection"
    ).all(),
  ]);
  const collRows = collRes.results || [];

  const perCollection = {};
  let totalDocs = 0;
  let totalChunks = 0;
  for (const r of collRows || []) {
    perCollection[r.collection] = Number(r.docs || 0);
    totalDocs += Number(r.docs || 0);
    totalChunks += Number(r.chunks || 0);
  }

  return jsonResp({
    ready: true,
    index: {
      documents: totalDocs,
      vectors: totalChunks,
      chunks_total: totalChunks,
      dimension: 1024,
      embedding_model: "D1 FTS5 + bge-reranker",
      per_collection: perCollection,
      hnsw: {},
    },
    device: "edge",
    load_seconds: 0.1,
    llm: {
      available: true,
      provider: "Workers AI",
      model: PRIMARY_LLM,
    },
    reranker: {
      model: RERANK_MODEL,
      loaded: true,
      error: null,
    },
    vocabulary: {
      crops: lex.canonical.crops || [],
      states: lex.canonical.locations || [],
    },
  });
}

async function handleQuery(request, env) {
  let body;
  try {
    body = await request.json();
  } catch {
    return errorResp(422, "Invalid JSON body");
  }

  const rawQuery = String(body?.query || "").replace(/\s+/g, " ").trim();
  if (rawQuery.length < 3 || rawQuery.length > 1000) {
    return errorResp(422, "query must be between 3 and 1000 characters");
  }

  const t0 = Date.now();
  const timings = {};
  const filtersIn = body.filters || {};
  const autoFilters = body.auto_filters !== false;
  const wantRerank = Boolean(body.rerank);
  const topK = Math.min(10, Math.max(1, Number(body.top_k) || 5));

  const lex = await getLexicon(env);
  const entities = extractEntities(lex, rawQuery);
  const nonEmptyEntities = {};
  for (const [k, v] of Object.entries(entities)) {
    if (v.length) nonEmptyEntities[k] = v;
  }

  const flt = {
    crops: [...new Set((filtersIn.crops || []).map((c) => canonicalize(lex, "crops", c)).filter(Boolean))],
    states: [...new Set((filtersIn.states || []).map((s) => canonicalize(lex, "locations", s)).filter(Boolean))],
    seasons: [...new Set((filtersIn.seasons || []).filter((s) => ["kharif", "rabi", "zaid"].includes(s)))],
    collections: [...new Set((filtersIn.collections || []).map(String).filter(Boolean))].slice(0, 20),
    min_year: Number.isInteger(filtersIn.min_year) && filtersIn.min_year >= 1900 && filtersIn.min_year <= 2100
      ? filtersIn.min_year
      : null,
  };
  if (autoFilters) {
    flt.crops = [...new Set([...flt.crops, ...entities.crops])].sort();
    flt.states = [...new Set([...flt.states, ...entities.locations])].sort();
    flt.seasons = [...new Set([...flt.seasons, ...entities.seasons])].sort();
  }

  // If Hindi/Hinglish and few English tokens, enrich search terms via Workers AI
  let translatedTerms = "";
  const lang = detectQueryLanguage(rawQuery);
  if (lang === "hi" || tokenizeQuery(rawQuery).length < 2) {
    translatedTerms = await translateToEnglishKeywords(env, rawQuery);
  }
  const ftsQueries = buildFtsQueries(lex, rawQuery, entities, translatedTerms);
  timings.understand = Date.now() - t0;

  // D1 FTS5 BM25 retrieval
  const t1 = Date.now();
  const whereExtra = [];
  const baseBinds = [];
  if (flt.collections.length) {
    whereExtra.push(`c.collection IN (${flt.collections.map(() => "?").join(",")})`);
    baseBinds.push(...flt.collections);
  }
  if (flt.min_year != null) {
    whereExtra.push("c.pub_year >= ?");
    baseBinds.push(flt.min_year);
  }
  const extraSql = whereExtra.length ? ` AND ${whereExtra.join(" AND ")}` : "";

  const candidateMap = new Map();
  for (const ftsQ of ftsQueries) {
    try {
      const sql = `
        SELECT c.id AS chunk_id, c.document_id, c.parent_id, c.text, c.heading_path,
               c.page_start, c.page_end, c.crops, c.states, c.seasons,
               c.is_recommendation_block, c.contains_table, c.doc_title AS title,
               c.collection, d.source_uri, d.publisher, d.publication_date, d.source_type,
               bm25(chunks_fts, 2.5, 1.5, 1.0, 2.0, 2.0) AS bm25_score
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.rowid
        JOIN documents d ON d.id = c.document_id
        WHERE chunks_fts MATCH ?${extraSql}
        ORDER BY bm25_score
        LIMIT 60`;
      const { results } = await env.DB.prepare(sql).bind(ftsQ, ...baseBinds).all();
      for (const r of results || []) {
        if (!candidateMap.has(r.chunk_id)) {
          candidateMap.set(r.chunk_id, {
            chunk_id: r.chunk_id,
            document_id: r.document_id,
            parent_id: r.parent_id,
            text: r.text,
            heading_path: jsonList(r.heading_path),
            page_start: r.page_start,
            page_end: r.page_end,
            crops: jsonList(r.crops),
            states: jsonList(r.states),
            seasons: jsonList(r.seasons),
            is_recommendation_block: Boolean(r.is_recommendation_block),
            contains_table: Boolean(r.contains_table),
            title: r.title || "(untitled)",
            source_uri: r.source_uri,
            publisher: r.publisher,
            publication_date: r.publication_date,
            collection: r.collection,
            source_type: r.source_type,
            bm25_score: Number(r.bm25_score || 0),
          });
        }
      }
      if (candidateMap.size >= 30) break;
    } catch {
      // Ignore malformed FTS query and try next fallback
    }
  }
  const pool = [...candidateMap.values()];
  timings.retrieve = Date.now() - t1;

  // Strict -> Soft -> None metadata filter ladder
  const hasMetaFilter = flt.crops.length > 0 || flt.states.length > 0 || flt.seasons.length > 0;
  const levels = hasMetaFilter ? [["strict", "strict"], ["soft", "soft"], ["none", "none"]] : [["none", "none"]];
  const ladder = [];
  let chosen = [];
  let levelUsed = "none";

  for (const [lvl, mode] of levels) {
    const filtered = mode === "none" ? pool : pool.filter((r) => matchesFilter(r, flt, mode));
    ladder.push({ level: lvl, dense: 0, sparse: filtered.length, fused: filtered.length });
    levelUsed = lvl;
    chosen = filtered;
    if (filtered.length >= MIN_HITS) break;
  }

  chosen = diversify(chosen, 2).slice(0, wantRerank ? 20 : 12);
  chosen.forEach((r, idx) => {
    r.sparse_rank = idx + 1;
    r.dense_rank = null;
    r.dense_score = null;
    r.fused_score = 1 / (60 + idx + 1);
    r.rerank_score = null;
  });

  // Neural cross-encoder rerank via Cloudflare Workers AI (bge-reranker-base)
  const warnings = [];
  const t2 = Date.now();
  const rerankQuery = translatedTerms && lang === "hi" ? `${rawQuery} ${translatedTerms}` : rawQuery;
  const scoreMap = await runReranker(env, rerankQuery, chosen);
  if (scoreMap && scoreMap.size > 0) {
    const neuralOrder = chosen
      .map((r, idx) => ({ idx, p: scoreMap.get(idx) ?? 0 }))
      .sort((a, b) => b.p - a.p);
    const neuralRankByIdx = new Map();
    neuralOrder.forEach((x, rankIdx) => neuralRankByIdx.set(x.idx, rankIdx + 1));

    chosen.forEach((r, idx) => {
      const p = Math.min(0.999, Math.max(0.001, scoreMap.get(idx) ?? 0.01));
      r.dense_rank = neuralRankByIdx.get(idx) || null;
      r.dense_score = p;
      // Weighted RRF combining neural rank (weight 1.4) + BM25 rank (weight 1.0)
      r.fused_score = 1.4 / (60 + (r.dense_rank || 60)) + 1.0 / (60 + r.sparse_rank);
      if (wantRerank) {
        // Convert probability p to logit so UI's sigmoid(rerank_score) recovers exact p
        r.rerank_score = Math.log(p / (1 - p));
      }
    });
    chosen.sort((a, b) => (wantRerank ? (b.rerank_score ?? -99) - (a.rerank_score ?? -99) : b.fused_score - a.fused_score));
    ladder[ladder.length - 1].dense = scoreMap.size;
  } else if (wantRerank) {
    warnings.push("Neural reranker unavailable right now; showing BM25 ranking.");
  }
  timings.rerank = Date.now() - t2;

  const evidence = chosen.slice(0, topK).map((r, i) => ({
    rank: i + 1,
    chunk_id: r.chunk_id,
    document_id: r.document_id,
    parent_id: r.parent_id,
    text: r.text,
    heading_path: r.heading_path,
    page_start: r.page_start,
    page_end: r.page_end,
    crops: r.crops,
    states: r.states,
    seasons: r.seasons,
    is_recommendation_block: r.is_recommendation_block,
    contains_table: r.contains_table,
    title: r.title,
    source_uri: r.source_uri,
    publisher: r.publisher,
    publication_date: r.publication_date,
    collection: r.collection,
    source_type: r.source_type,
    fused_score: r.fused_score,
    dense_rank: r.dense_rank,
    sparse_rank: r.sparse_rank,
    dense_score: r.dense_score,
    rerank_score: r.rerank_score,
  }));

  if (levelUsed === "none" && hasMetaFilter) {
    warnings.push("No passages matched your crop/state/season filters, so results are from the whole library.");
  }
  timings.total = Date.now() - t0;

  return jsonResp({
    query: rawQuery,
    entities: nonEmptyEntities,
    applied_filters: flt,
    filter_level: levelUsed,
    ladder,
    evidence,
    warnings,
    timings_ms: timings,
  });
}

async function handleAnswer(request, env) {
  let body;
  try {
    body = await request.json();
  } catch {
    return errorResp(422, "Invalid JSON body");
  }
  const query = String(body?.query || "").trim();
  const chunkIds = (body?.chunk_ids || []).map(Number).filter((n) => Number.isInteger(n) && n > 0).slice(0, 10);
  if (query.length < 3 || !chunkIds.length) {
    return errorResp(422, "query and chunk_ids are required");
  }

  const ph = chunkIds.map(() => "?").join(",");
  const { results } = await env.DB.prepare(
    `SELECT id, doc_title AS title, text, page_start, page_end FROM chunks WHERE id IN (${ph})`
  ).bind(...chunkIds).all();

  const byId = new Map((results || []).map((r) => [r.id, r]));
  const rows = chunkIds.map((id) => byId.get(id)).filter(Boolean);
  if (!rows.length) return errorResp(404, "None of the requested chunks exist");

  const context = rows
    .map((r, i) => `[S${i + 1}] ${r.title} (${pagesStr(r)})\n${r.text}`)
    .join("\n\n");

  const langPref = body?.language || "auto";
  const lang = langPref === "auto" ? detectQueryLanguage(query) : langPref;
  const instruction = lang === "hi"
    ? "Answer in simple Hindi (Devanagari script)."
    : "Answer in clear, simple English.";
  const userPrompt = `Sources:\n${context}\n\nQuestion: ${query}\n\n${instruction}`;

  const t0 = Date.now();
  let text, model;
  try {
    ({ text, model } = await runGroundedLLM(env, SYSTEM_PROMPT, userPrompt));
  } catch (err) {
    return jsonResp({
      status: "error",
      text: "",
      provider: "Workers AI",
      message: String(err?.message || err).slice(0, 300),
    });
  }
  const latency_ms = Date.now() - t0;

  if (text.includes("INSUFFICIENT_EVIDENCE")) {
    return jsonResp({
      status: "insufficient_evidence",
      text: "",
      provider: "Workers AI",
      model,
      latency_ms,
      message: "The retrieved sources do not answer this question.",
    });
  }

  const citedSet = new Set();
  const invalidSet = new Set();
  for (const m of text.matchAll(/\[S(\d+)\]/g)) {
    const n = Number(m[1]);
    if (n >= 1 && n <= rows.length) citedSet.add(n);
    else invalidSet.add(n);
  }

  const lex = await getLexicon(env);
  const srcPesticides = new Set(extractEntities(lex, rows.map((r) => r.text).join(" ")).pesticides);
  const ansPesticides = extractEntities(lex, text).pesticides;
  const unverified_chemicals = ansPesticides.filter((p) => !srcPesticides.has(p));

  return jsonResp({
    status: "answered",
    text,
    language: lang,
    provider: "Workers AI",
    model,
    latency_ms,
    cited_sources: [...citedSet].sort((a, b) => a - b),
    invalid_citations: [...invalidSet].sort((a, b) => a - b),
    unverified_quantities: unverifiedQuantities(text, rows),
    unverified_chemicals,
  });
}

async function handleDocuments(env) {
  const { results } = await env.DB.prepare(
    `SELECT id, collection, title, source_uri, publisher, publication_date,
            language, source_type, chunk_count AS chunks, page_count AS pages
     FROM documents
     ORDER BY collection, title`
  ).all();
  return jsonResp(results || []);
}

async function handleChunk(chunkId, env) {
  const r = await env.DB.prepare(
    `SELECT c.id AS chunk_id, c.document_id, c.parent_id, c.text, c.heading_path,
            c.page_start, c.page_end, c.crops, c.states, c.seasons,
            c.is_recommendation_block, c.contains_table, c.doc_title AS title,
            c.collection, d.source_uri, d.publisher, d.publication_date, d.source_type
     FROM chunks c JOIN documents d ON d.id = c.document_id
     WHERE c.id = ?`
  ).bind(chunkId).first();

  if (!r) return errorResp(404, `Chunk ${chunkId} not found`);

  let parent_text = null;
  if (r.parent_id != null) {
    const { results: siblings } = await env.DB.prepare(
      "SELECT text FROM chunks WHERE parent_id = ? ORDER BY ordinal"
    ).bind(r.parent_id).all();
    if (siblings?.length) {
      parent_text = siblings.map((s) => s.text).join("\n\n");
    }
  }

  return jsonResp({
    ...r,
    heading_path: jsonList(r.heading_path),
    crops: jsonList(r.crops),
    states: jsonList(r.states),
    seasons: jsonList(r.seasons),
    is_recommendation_block: Boolean(r.is_recommendation_block),
    contains_table: Boolean(r.contains_table),
    parent_text,
  });
}

async function handlePages(docId, url, env) {
  const doc = await env.DB.prepare(
    "SELECT id, title, page_count FROM documents WHERE id = ?"
  ).bind(docId).first();
  if (!doc) return errorResp(404, `Document ${docId} not found`);

  const start = Math.max(1, Number(url.searchParams.get("start")) || 1);
  const rawEnd = Number(url.searchParams.get("end")) || start;
  const end = Math.min(Math.max(start, rawEnd), start + 4);

  const { results } = await env.DB.prepare(
    `SELECT page_start, page_end, text
     FROM chunks
     WHERE document_id = ? AND page_start IS NOT NULL AND page_start <= ? AND page_end >= ?
     ORDER BY page_start, ordinal`
  ).bind(docId, end, start).all();

  const byPage = new Map();
  for (const r of results || []) {
    const p = Math.max(start, Math.min(end, Number(r.page_start)));
    if (!byPage.has(p)) byPage.set(p, []);
    byPage.get(p).push(r.text);
  }
  const pages = [...byPage.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([page, texts]) => ({ page, text: texts.join("\n\n") }));

  return jsonResp({
    title: doc.title,
    pages,
    total_pages: doc.page_count,
  });
}

// ------------------------------------------------------------------ Worker entrypoint
export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const { pathname } = url;
    const method = request.method;

    // Static UI assets served from D1 ui_assets (cached per isolate + HTTP Cache-Control)
    if (method === "GET" && (pathname === "/" || pathname === "/index.html")) {
      const a = await getAsset(env, "index.html");
      if (!a) return errorResp(503, "UI assets not initialized");
      return new Response(a.body, {
        headers: {
          "Content-Type": a.contentType,
          "Cache-Control": "no-cache",
          "X-Content-Type-Options": "nosniff",
          "X-Frame-Options": "DENY",
          "Referrer-Policy": "no-referrer",
        },
      });
    }
    if (method === "GET" && (pathname === "/static/styles.css" || pathname === "/static/app.js")) {
      const key = pathname.slice("/static/".length);
      const a = await getAsset(env, key);
      if (!a) return errorResp(404, "Asset not found");
      return new Response(a.body, {
        headers: {
          "Content-Type": a.contentType,
          "Cache-Control": "public, max-age=3600",
          "X-Content-Type-Options": "nosniff",
        },
      });
    }

    // JSON API
    try {
      if (method === "GET" && pathname === "/api/info") return await handleInfo(env);
      if (method === "POST" && pathname === "/api/query") return await handleQuery(request, env);
      if (method === "POST" && pathname === "/api/answer") return await handleAnswer(request, env);
      if (method === "GET" && pathname === "/api/documents") return await handleDocuments(env);

      const chunkMatch = pathname.match(/^\/api\/chunks\/(\d+)$/);
      if (method === "GET" && chunkMatch) return await handleChunk(Number(chunkMatch[1]), env);

      const pagesMatch = pathname.match(/^\/api\/documents\/(\d+)\/pages$/);
      if (method === "GET" && pagesMatch) return await handlePages(Number(pagesMatch[1]), url, env);

      return errorResp(404, "Not found");
    } catch (err) {
      console.error(JSON.stringify({ event: "worker_error", path: pathname, error: String(err?.message || err) }));
      return errorResp(500, "Internal server error");
    }
  },
};
