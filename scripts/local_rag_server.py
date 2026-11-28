#!/usr/bin/env python
"""Web UI server for the local (Postgres-free) RAG built by ``scripts/local_rag_build.py``.

Serves the single-page UI in ``ui/`` and a small JSON API on top of the same retrieval stack
used by ``scripts/local_rag_chat.py``:

    query -> lexicon entities -> filter ladder (strict/soft/none)
          -> FAISS HNSW + BM25 -> weighted RRF -> diversity cap
          -> optional cross-encoder rerank -> top-k evidence
          -> optional grounded LLM answer with [S#] citations + dose/number verification

Run
---
    .python312\\python.exe scripts\\local_rag_server.py                 # http://127.0.0.1:8080
    .python312\\python.exe scripts\\local_rag_server.py --port 9000 --device cpu

LLM answers need an API key in the environment or in ``.env`` (GEMINI_API_KEY,
DEEPSEEK_API_KEY, ...) for a provider enabled in ``config/llm_providers.yaml``.
Without one, the UI still works and shows verified source passages only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import threading
import time
import webbrowser
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "ui"
RAW_DIR = ROOT / "data" / "raw"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)  # Settings, .env and config/ paths are relative to the repo root
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
import yaml  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

try:  # API keys from .env (python-dotenv ships with pydantic-settings)
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:  # pragma: no cover
    pass

from _local_rag import MANIFEST_PATH, DB_PATH, build_components, load_index, load_manifest, load_settings  # noqa: E402
from app.domain.models import Candidate, MetadataFilter  # noqa: E402
from app.embeddings.providers.sentence_transformer import SentenceTransformerEmbedding  # noqa: E402
from app.generation.language import detect_query_language  # noqa: E402
from app.ingestion.cleaners.normalizer import digits_to_ascii  # noqa: E402
from app.retrieval.fusion.rrf import reciprocal_rank_fusion  # noqa: E402

MIN_HITS = 3
_PAGE_MARKER = re.compile(r"^---\s*Page\s+(\d+)\s*---\s*$", re.MULTILINE)
# Numbers that carry agronomic meaning (doses, rates, intervals). Used to flag LLM output
# that states a quantity which does not appear in any of the cited source passages.
_QUANTITY = re.compile(
    r"(\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?)\s*"
    r"(%|ml|mL|l\b|lit|litre|liter|g\b|gm|gram|kg|q\b|qtl|quintal|t\b|tonne|ppm|"
    r"ha\b|hectare|acre|days?|weeks?|cm|mm)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = (
    "You are an Indian agricultural extension assistant. Answer ONLY from the numbered sources "
    "provided. Rules:\n"
    "1. Cite every factual sentence with its source tag, e.g. [S1] or [S2][S3].\n"
    "2. Never invent doses, chemical names, product names, intervals or registration numbers. "
    "Copy quantities exactly as written in the sources.\n"
    "3. If the sources do not contain an answer, reply exactly: INSUFFICIENT_EVIDENCE\n"
    "4. Format in Markdown: a one or two sentence summary first, then a '### What to do' list, then "
    "'### Safety precautions' if relevant, then '### Not covered by the sources' if parts of the "
    "question are unanswered.\n"
    "5. Keep it practical and short, written for a farmer.\n"
)


# --------------------------------------------------------------------------- request models
class Filters(BaseModel):
    crops: list[str] = Field(default_factory=list, max_length=10)
    states: list[str] = Field(default_factory=list, max_length=10)
    seasons: list[Literal["kharif", "rabi", "zaid"]] = Field(default_factory=list)
    collections: list[str] = Field(default_factory=list, max_length=20)
    min_year: int | None = Field(None, ge=1900, le=2100)

    @field_validator("crops", "states")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return [s.strip().lower()[:80] for s in v if s and s.strip()]


class QueryIn(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    filters: Filters = Field(default_factory=Filters)
    auto_filters: bool = True
    rerank: bool = False
    top_k: int = Field(5, ge=1, le=10)


class AnswerIn(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000)
    chunk_ids: list[int] = Field(..., min_length=1, max_length=10)
    language: Literal["auto", "en", "hi"] = "auto"


# --------------------------------------------------------------------------- engine
@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Short-lived read-only connection (safe across FastAPI's worker threads)."""
    conn = sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _jlist(value: str | None) -> list[str]:
    try:
        data = json.loads(value) if value else []
    except json.JSONDecodeError:
        return []
    return [str(x) for x in data] if isinstance(data, list) else []


class Engine:
    def __init__(self, device: str, rerank_device: str, on_stage: Any = None) -> None:
        def _stage(msg: str) -> None:
            if on_stage:
                on_stage(msg)

        t0 = time.perf_counter()
        _stage("Reading index manifest…")
        self.settings = load_settings()
        self.manifest = load_manifest(MANIFEST_PATH)

        model_name = self.settings.embedding.model_name
        built_with = self.manifest.get("embedding_model")
        if built_with and Path(built_with).exists():
            model_name = built_with  # the exact local model the index was embedded with
        if device == "auto":
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.device = device
        self.rerank_device = device if rerank_device == "auto" else rerank_device
        emb_settings = self.settings.embedding.model_copy(update={"model_name": model_name, "device": device})
        self.embedder = SentenceTransformerEmbedding(emb_settings)

        _stage("Loading FAISS & BM25 indexes…")
        self.dense, self.sparse, self.store, conn = load_index(self.settings)
        conn.close()
        _, _, self.lexicon = build_components(self.settings)

        with _connect() as c:
            rows = c.execute("SELECT id, collection FROM documents").fetchall()
            self.doc_collection = {r["id"]: r["collection"] for r in rows}
            by_coll: dict[str, list[int]] = {}
            for cid, did in c.execute("SELECT id, document_id FROM chunks WHERE kind = 'child'"):
                by_coll.setdefault(self.doc_collection.get(did, ""), []).append(cid)
        self.collection_ids = {k: np.asarray(sorted(v), dtype=np.int64) for k, v in by_coll.items()}

        self._lock = threading.Lock()
        self._reranker = None
        self._reranker_error: str | None = None
        _stage(f"Loading embedding model on {device.upper()}…")
        self.embedder.embed_query("warm up")  # load the model now, not on the first question
        self.load_seconds = round(time.perf_counter() - t0, 1)

    # ------------------------------------------------------------------ llm provider
    def llm_provider(self) -> dict[str, Any] | None:
        path = Path(self.settings.paths.llm_providers_file)
        if not path.exists():
            return None
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            return None
        usable = [
            p for p in (data.get("providers") or [])
            if p.get("enabled", True)
            and p.get("adapter") in ("gemini", "openai_compatible", "openai")
            and os.environ.get(p.get("api_key_env") or "")
            and "{" not in str(p.get("base_url") or "")
            and not str(p.get("model", "")).startswith("SET-")
        ]
        return sorted(usable, key=lambda p: p.get("priority", 99))[0] if usable else None

    def info(self) -> dict[str, Any]:
        p = self.llm_provider()
        lex = self.lexicon
        return {
            "index": {
                "documents": self.manifest.get("documents"),
                "vectors": self.manifest.get("vectors"),
                "chunks_total": self.manifest.get("chunks_total"),
                "dimension": self.manifest.get("dimension"),
                "embedding_model": Path(str(self.manifest.get("embedding_model", ""))).name,
                "per_collection": self.manifest.get("per_collection", {}),
                "hnsw": self.manifest.get("hnsw", {}),
            },
            "device": self.device,
            "load_seconds": self.load_seconds,
            "llm": {"available": p is not None, "provider": p.get("name") if p else None,
                    "model": p.get("model") if p else None},
            "reranker": {"model": self.settings.reranker.model_name, "loaded": self._reranker is not None,
                         "error": self._reranker_error},
            "vocabulary": {
                "crops": sorted(lex.canonical_names("crops")),
                "states": sorted(lex.canonical_names("locations")),
            },
        }

    # ------------------------------------------------------------------ retrieval
    def _allowed(self, flt: MetadataFilter | None, mode: str, collections: list[str]) -> np.ndarray | None:
        ids = self.store.allowed_ids(flt, mode=mode) if flt is not None and not flt.is_empty() else None
        if collections:
            coll = np.concatenate([self.collection_ids.get(c, np.zeros(0, np.int64)) for c in collections])
            ids = coll if ids is None else np.intersect1d(ids, coll)
        return ids

    def _diversify(self, cands: list[Candidate], cap: int) -> list[Candidate]:
        per_parent: Counter[int] = Counter()
        out: list[Candidate] = []
        for c in cands:
            meta = self.store.get(c.chunk_id)
            if meta is None:
                continue
            key = meta.parent_id if meta.parent_id is not None else -c.chunk_id
            if per_parent[key] >= cap:
                continue
            per_parent[key] += 1
            out.append(c)
        return out

    def _rerank(self, query: str, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(self.settings.reranker.model_name, device=self.rerank_device)
                self._reranker_error = None
            except Exception as exc:  # noqa: BLE001 - surfaced to the UI as a warning
                self._reranker_error = f"{type(exc).__name__}: {exc}"[:300]
                return rows, f"Reranker unavailable ({self._reranker_error}); showing fused ranking."
        passages = [f"{' > '.join(r['heading_path'])}\n{r['text']}" for r in rows]
        scores = self._reranker.predict([(query, p) for p in passages], batch_size=self.settings.reranker.batch_size)
        for r, s in zip(rows, scores, strict=True):
            r["rerank_score"] = float(s)
        return sorted(rows, key=lambda r: r["rerank_score"], reverse=True), None

    def query(self, body: QueryIn) -> dict[str, Any]:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        q = re.sub(r"\s+", " ", body.query).strip()
        ents = self.lexicon.extract(q)
        canon = " ".join(sorted({c for f in ("crops", "pests", "diseases", "pesticides", "fertilizers",
                                             "locations", "seasons") for c in getattr(ents, f)}))
        lex = self.lexicon
        f = body.filters
        flt = MetadataFilter(
            crops={lex.canonicalize("crops", c) or c for c in f.crops},
            states={lex.canonicalize("locations", s) or s for s in f.states},
            seasons=set(f.seasons),
            min_publication_year=f.min_year,
        )
        if body.auto_filters:
            flt.crops |= set(ents.crops)
            flt.states |= set(ents.locations)
            flt.seasons |= set(ents.seasons)
        expanded = f"{q} {canon}".strip()
        timings["understand"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        with self._lock:
            qvec = np.asarray(self.embedder.embed_query(expanded), dtype=np.float32)
        timings["embed"] = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        levels: list[tuple[str, MetadataFilter | None, str]] = []
        if not flt.is_empty():
            levels += [("strict", flt, "strict"), ("soft", flt, "soft")]
        levels.append(("none", None, "soft"))
        ladder: list[dict[str, Any]] = []
        fused: list[Candidate] = []
        level_used = "none"
        rs = self.settings.retrieval
        for level, lf, mode in levels:
            ids = self._allowed(lf, mode, f.collections)
            if ids is not None and len(ids) == 0:
                ladder.append({"level": level, "dense": 0, "sparse": 0, "fused": 0})
                continue
            d = [(cid, s) for cid, s in self.dense.search(qvec, rs.dense_top_k, ids) if cid in self.store]
            s = [(cid, sc) for cid, sc in self.sparse.search(expanded, rs.sparse_top_k, ids) if cid in self.store]
            fused = reciprocal_rank_fusion({"dense": d, "sparse": s}, k=rs.rrf_k,
                                           weights={"dense": rs.dense_weight, "sparse": rs.sparse_weight})
            level_used = level
            ladder.append({"level": level, "dense": len(d), "sparse": len(s), "fused": len(fused)})
            if len({c for c, _ in d} | {c for c, _ in s}) >= MIN_HITS:
                break
        cands = self._diversify(fused, rs.max_chunks_per_parent)[: rs.candidate_pool]
        timings["retrieve"] = (time.perf_counter() - t2) * 1000

        top = cands[: rs.rerank_top_n]
        rows = self._rows([c.chunk_id for c in top])
        ordered = []
        for c in top:
            r = rows.get(c.chunk_id)
            if r is None:
                continue
            r.update(fused_score=c.fused_score, dense_rank=c.dense_rank, sparse_rank=c.sparse_rank,
                     dense_score=c.dense_score, rerank_score=None)
            ordered.append(r)
        warnings: list[str] = []
        if body.rerank and ordered:
            t3 = time.perf_counter()
            with self._lock:
                ordered, warn = self._rerank(q, ordered)
            if warn:
                warnings.append(warn)
            timings["rerank"] = (time.perf_counter() - t3) * 1000
        ordered = ordered[: body.top_k]
        for i, r in enumerate(ordered, 1):
            r["rank"] = i
        if level_used == "none" and not flt.is_empty():
            warnings.append("No passages matched your crop/state/season filters, so results are from the whole library.")
        timings["total"] = (time.perf_counter() - t0) * 1000
        return {
            "query": q,
            "entities": {k: v for k, v in ents.to_dict().items() if v},
            "applied_filters": {"crops": sorted(flt.crops), "states": sorted(flt.states),
                                "seasons": sorted(flt.seasons), "collections": f.collections,
                                "min_year": f.min_year},
            "filter_level": level_used,
            "ladder": ladder,
            "evidence": ordered,
            "warnings": warnings,
            "timings_ms": {k: round(v, 1) for k, v in timings.items()},
        }

    def _rows(self, chunk_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not chunk_ids:
            return {}
        ph = ",".join("?" * len(chunk_ids))
        with _connect() as c:
            rows = c.execute(
                f"""SELECT c.id, c.document_id, c.parent_id, c.text, c.heading_path, c.page_start, c.page_end,
                           c.crops, c.states, c.seasons, c.is_recommendation_block, c.contains_table,
                           d.title, d.source_uri, d.publisher, d.publication_date, d.collection, d.source_type
                    FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id IN ({ph})""",
                chunk_ids,
            ).fetchall()
        out: dict[int, dict[str, Any]] = {}
        for r in rows:
            out[r["id"]] = {
                "chunk_id": r["id"], "document_id": r["document_id"], "parent_id": r["parent_id"],
                "text": r["text"], "heading_path": _jlist(r["heading_path"]),
                "page_start": r["page_start"], "page_end": r["page_end"],
                "crops": _jlist(r["crops"]), "states": _jlist(r["states"]), "seasons": _jlist(r["seasons"]),
                "is_recommendation_block": bool(r["is_recommendation_block"]),
                "contains_table": bool(r["contains_table"]),
                "title": r["title"] or "(untitled)", "source_uri": r["source_uri"], "publisher": r["publisher"],
                "publication_date": r["publication_date"], "collection": r["collection"],
                "source_type": r["source_type"],
            }
        return out

    # ------------------------------------------------------------------ answer
    def answer(self, body: AnswerIn) -> dict[str, Any]:
        provider = self.llm_provider()
        if provider is None:
            return {"status": "unavailable", "text": "", "provider": None,
                    "message": "No LLM configured. Set GEMINI_API_KEY or DEEPSEEK_API_KEY in .env and restart."}
        rows_by_id = self._rows(body.chunk_ids)
        rows = [rows_by_id[c] for c in body.chunk_ids if c in rows_by_id]
        if not rows:
            raise HTTPException(404, "None of the requested chunks exist")
        context = "\n\n".join(
            f"[S{i}] {r['title']} ({_pages(r)})\n{r['text']}" for i, r in enumerate(rows, 1)
        )
        lang = detect_query_language(body.query) if body.language == "auto" else body.language
        instruction = (
            "Answer in simple Hindi (Devanagari script)."
            if lang == "hi"
            else "Answer in clear, simple English."
        )
        user = f"Sources:\n{context}\n\nQuestion: {body.query}\n\n{instruction}"
        t0 = time.perf_counter()
        try:
            text = _call_llm(provider, SYSTEM_PROMPT, user, self.settings.generation.temperature)
        except Exception as exc:  # noqa: BLE001 - provider errors are reported, not raised
            return {"status": "error", "text": "", "provider": provider["name"],
                    "message": f"{provider['name']} failed: {type(exc).__name__}: {str(exc)[:300]}"}
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if "INSUFFICIENT_EVIDENCE" in text:
            return {"status": "insufficient_evidence", "text": "", "provider": provider["name"],
                    "model": provider.get("model"), "latency_ms": ms,
                    "message": "The retrieved sources do not answer this question."}
        cited = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", text) if 1 <= int(n) <= len(rows)})
        invalid = sorted({int(n) for n in re.findall(r"\[S(\d+)\]", text) if not 1 <= int(n) <= len(rows)})
        src_pesticides = self.lexicon.extract(" ".join(r["text"] for r in rows)).pesticides
        ans_pesticides = self.lexicon.extract(text).pesticides
        return {
            "status": "answered", "text": text, "language": lang, "provider": provider["name"],
            "model": provider.get("model"), "latency_ms": ms, "cited_sources": cited,
            "invalid_citations": invalid,
            "unverified_quantities": _unverified_quantities(text, rows),
            "unverified_chemicals": sorted(ans_pesticides - src_pesticides),
        }

    # ------------------------------------------------------------------ browsing
    def documents(self) -> list[dict[str, Any]]:
        with _connect() as c:
            rows = c.execute(
                """SELECT d.id, d.collection, d.title, d.source_uri, d.publisher, d.publication_date,
                          d.language, d.source_type, COUNT(c.id) AS chunks,
                          MAX(c.page_end) AS pages
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.id AND c.kind = 'child'
                   GROUP BY d.id ORDER BY d.collection, d.title"""
            ).fetchall()
        return [dict(r) for r in rows]

    def chunk(self, chunk_id: int) -> dict[str, Any]:
        r = self._rows([chunk_id]).get(chunk_id)
        if r is None:
            raise HTTPException(404, f"Chunk {chunk_id} not found")
        if r["parent_id"] is not None:
            with _connect() as c:
                p = c.execute("SELECT text FROM chunks WHERE id = ?", (r["parent_id"],)).fetchone()
            r["parent_text"] = p["text"] if p else None
        else:
            r["parent_text"] = None
        return r

    def pages(self, document_id: int, start: int, end: int) -> dict[str, Any]:
        with _connect() as c:
            d = c.execute("SELECT id, collection, source_uri, title FROM documents WHERE id = ?",
                          (document_id,)).fetchone()
        if d is None:
            raise HTTPException(404, f"Document {document_id} not found")
        path = _resolve_source(d["collection"], d["source_uri"])
        if path is None:
            raise HTTPException(404, "Original source file is not available under data/raw")
        text = path.read_text(encoding="utf-8", errors="replace")
        marks = list(_PAGE_MARKER.finditer(text))
        if not marks:
            return {"title": d["title"], "pages": [{"page": None, "text": text[:20000]}], "total_pages": None}
        end = min(max(start, end), start + 4)
        pages = []
        for i, m in enumerate(marks):
            n = int(m.group(1))
            if start <= n <= end:
                stop = marks[i + 1].start() if i + 1 < len(marks) else len(text)
                pages.append({"page": n, "text": text[m.end():stop].strip()})
        return {"title": d["title"], "pages": pages, "total_pages": int(marks[-1].group(1))}


def _pages(r: dict[str, Any]) -> str:
    if r["page_start"] is None:
        return "page n/a"
    if r["page_start"] == r["page_end"]:
        return f"page {r['page_start']}"
    return f"pages {r['page_start']}-{r['page_end']}"


def _resolve_source(collection: str, source_uri: str) -> Path | None:
    name = source_uri.removeprefix("file://")
    if not name or "/" in name or "\\" in name or ".." in name or not RAW_DIR.exists():
        return None
    root = RAW_DIR.resolve()
    for src in RAW_DIR.iterdir():
        if not src.is_dir():
            continue
        p = (src / collection / name).resolve()
        if p.is_file() and p.is_relative_to(root):
            return p
    return None


def _norm_num(s: str) -> str:
    return re.sub(r"\s+", "", s.replace(",", ".").replace("–", "-")).lower()


def _unverified_quantities(answer: str, rows: list[dict[str, Any]]) -> list[str]:
    """Quantities in the answer whose number never appears in any cited passage."""
    sources = digits_to_ascii(" ".join(r["text"] for r in rows))
    ans_norm = digits_to_ascii(answer)
    source_numbers = {_norm_num(m) for m in re.findall(r"\d+(?:[.,]\d+)?", sources)}
    flagged: list[str] = []
    for m in _QUANTITY.finditer(ans_norm):
        nums = re.findall(r"\d+(?:[.,]\d+)?", m.group(1))
        if any(_norm_num(n) not in source_numbers for n in nums):
            q = m.group(0).strip()
            if q not in flagged:
                flagged.append(q)
    return flagged


def _call_llm(p: dict[str, Any], system: str, user: str, temperature: float) -> str:
    key = os.environ[p["api_key_env"]]
    max_out = min(2048, int(p.get("max_output_tokens", 2048)))
    timeout = float(p.get("timeout_seconds", 45))
    if p["adapter"] == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout * 1000)))
        resp = client.models.generate_content(
            model=p["model"], contents=user,
            config=types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                               max_output_tokens=max_out),
        )
        return (resp.text or "").strip()
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=p.get("base_url") or None, timeout=timeout)
    token_param = p.get("max_tokens_param", "max_tokens")
    resp = client.chat.completions.create(
        model=p["model"], temperature=temperature, **{token_param: max_out},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- app
class EngineLoader:
    """Holds an Engine (ready immediately, or loading in a background thread)."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine
        self.stage = "Ready" if engine is not None else "Starting…"
        self.error: str | None = None

    def start(self, device: str, rerank_device: str) -> None:
        def _run() -> None:
            try:
                eng = Engine(device, rerank_device, on_stage=lambda s: setattr(self, "stage", s))
                self.engine = eng
                self.stage = "Ready"
                print(f"Ready in {eng.load_seconds}s on {eng.device}.", flush=True)
            except Exception as exc:  # noqa: BLE001 - reported via /api/info
                self.error = f"{type(exc).__name__}: {exc}"
                print(f"Failed to load engine: {self.error}", file=sys.stderr, flush=True)

        threading.Thread(target=_run, name="engine-loader", daemon=True).start()

    def require(self) -> Engine:
        if self.error:
            raise HTTPException(500, f"Index failed to load: {self.error}")
        if self.engine is None:
            raise HTTPException(503, f"Index is still loading ({self.stage}). Try again in a few seconds.")
        return self.engine


def create_app(engine: Engine | EngineLoader) -> FastAPI:
    loader = engine if isinstance(engine, EngineLoader) else EngineLoader(engine)
    app = FastAPI(title="Agri-RAG local UI", docs_url="/api/docs", redoc_url=None)

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        if loader.error:
            return {"ready": False, "error": loader.error}
        if loader.engine is None:
            return {"ready": False, "stage": loader.stage}
        return {"ready": True, **loader.engine.info()}

    @app.post("/api/query")
    def query(body: QueryIn) -> dict[str, Any]:
        return loader.require().query(body)

    @app.post("/api/answer")
    def answer(body: AnswerIn) -> dict[str, Any]:
        return loader.require().answer(body)

    @app.get("/api/documents")
    def documents() -> list[dict[str, Any]]:
        return loader.require().documents()

    @app.get("/api/documents/{document_id}/pages")
    def pages(document_id: int, start: int = 1, end: int | None = None) -> dict[str, Any]:
        return loader.require().pages(document_id, max(1, start), end or start)

    @app.get("/api/chunks/{chunk_id}")
    def chunk(chunk_id: int) -> dict[str, Any]:
        return loader.require().chunk(chunk_id)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(UI_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=UI_DIR), name="static")
    return app


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda (embedding model)")
    ap.add_argument("--rerank-device", default="auto")
    ap.add_argument("--open", action="store_true", help="open the UI in the default browser")
    args = ap.parse_args()
    if not MANIFEST_PATH.exists():
        print("error: no local index. Build one first:\n  python scripts/local_rag_build.py --data data/raw/icar",
              file=sys.stderr)
        return 2
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print(f"Agri-RAG UI listening on {url} (loading index and embedding model in background…)", flush=True)
    loader = EngineLoader()
    loader.start(args.device, args.rerank_device)
    if args.open:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(loader), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
