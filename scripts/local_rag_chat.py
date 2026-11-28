#!/usr/bin/env python
"""Query the local (Postgres-free) RAG built by ``scripts/local_rag_build.py``.

Pipeline (identical shape to the production query path):

    query -> entity extraction -> filter ladder (strict/soft/none)
          -> FAISS HNSW top-50 + BM25 top-50
          -> weighted RRF -> diversity cap (2 per parent) -> top-10
          -> optional cross-encoder rerank -> top-5
          -> extractive answer, or grounded LLM answer with citations

Examples
--------
    python scripts/local_rag_chat.py "how to control stem borer in rice"
    python scripts/local_rag_chat.py "wheat rust" --crop wheat --state punjab --show 5
    python scripts/local_rag_chat.py "yellow rust management" --llm      # needs an API key
    python scripts/local_rag_chat.py --interactive
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _local_rag import (  # noqa: E402
    MANIFEST_PATH,
    allowed_ids,
    build_components,
    chunk_texts,
    load_index,
    load_manifest,
    load_settings,
)
from app.domain.models import MetadataFilter  # noqa: E402
from app.domain.models import Candidate  # noqa: E402
from app.embeddings.providers.sentence_transformer import (  # noqa: E402
    SentenceTransformerEmbedding,
)
from app.retrieval.fusion.rrf import reciprocal_rank_fusion  # noqa: E402

MIN_HITS = 3


def make_filter(args: argparse.Namespace, analysis_filters: MetadataFilter) -> MetadataFilter:
    flt = MetadataFilter(
        crops=set(args.crop or []) | analysis_filters.crops,
        states=set(args.state or []) | analysis_filters.states,
        seasons=set(args.season or []) | analysis_filters.seasons,
        source_types=set(args.source_type or []),
        document_types=set(args.doc_type or []),
        min_publication_year=args.min_year,
    )
    return flt


def diversify(cands: list[Candidate], store, cap: int) -> list[Candidate]:
    per_parent: Counter[int] = Counter()
    out: list[Candidate] = []
    for c in cands:
        meta = store.get(c.chunk_id)
        if meta is None:
            continue
        key = meta.parent_id if meta.parent_id is not None else -c.chunk_id
        if per_parent[key] >= cap:
            continue
        per_parent[key] += 1
        out.append(c)
    return out


def retrieve(args, settings, dense, sparse, store, embedder, query: str, lexicon):
    """Returns (candidates, filter_level, timings)."""
    ents = lexicon.extract(query) if lexicon is not None else None
    canon = ""
    analysis_filters = MetadataFilter()
    if ents is not None:
        canon = " ".join(sorted({c for f in ("crops", "pests", "diseases", "pesticides", "fertilizers", "locations", "seasons") for c in getattr(ents, f)}))
        analysis_filters = MetadataFilter(
            crops=set(ents.crops), states=set(ents.locations), seasons=set(ents.seasons)
        )
    dense_query = f"{query} {canon}".strip()
    sparse_query = f"{query} {canon}".strip()
    qvec = np.asarray(embedder.embed_query(dense_query), dtype=np.float32)

    flt = make_filter(args, analysis_filters)
    levels: list[tuple[str, MetadataFilter | None, str]] = []
    if not flt.is_empty():
        levels.append(("strict", flt, "strict"))
        levels.append(("soft", flt, "soft"))
    levels.append(("none", None, "soft"))

    level_used = "none"
    fused: list[Candidate] = []
    for level, f, mode in levels:
        ids = allowed_ids(store, f, mode) if f is not None else None
        d = dense.search(qvec, args.dense_top_k, ids)
        s = sparse.search(sparse_query, args.sparse_top_k, ids)
        d = [(cid, score) for cid, score in d if cid in store]
        s = [(cid, score) for cid, score in s if cid in store]
        fused = reciprocal_rank_fusion(
            {"dense": d, "sparse": s},
            k=settings.retrieval.rrf_k,
            weights={"dense": settings.retrieval.dense_weight, "sparse": settings.retrieval.sparse_weight},
        )
        level_used = level
        print(f"  filter={level:<6} dense={len(d):<3} sparse={len(s):<3} fused={len(fused)}")
        if len({cid for cid, _ in d} | {cid for cid, _ in s}) >= MIN_HITS:
            break

    cands = diversify(fused, store, settings.retrieval.max_chunks_per_parent)
    return cands[: settings.retrieval.candidate_pool], level_used


def rerank(args, settings, analysis_query: str, rows: list) -> list:
    if not args.rerank:
        return rows
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        print("warning: sentence-transformers unavailable, skipping rerank", file=sys.stderr)
        return rows
    model = CrossEncoder(settings.reranker.model_name, device=args.rerank_device)
    passages = [f"{' > '.join(r['heading_path_list'])}\n{r['text']}" for r in rows]
    scores = model.predict([(analysis_query, p) for p in passages], batch_size=settings.reranker.batch_size)
    for r, s in zip(rows, scores, strict=True):
        r["score"] = float(s)
    return sorted(rows, key=lambda r: r["score"], reverse=True)


def llm_config(settings) -> dict | None:
    path = Path(settings.paths.llm_providers_file)
    if not path.exists():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return None
    candidates = [
        p for p in (data.get("providers") or [])
        if p.get("enabled", True)
        and p.get("adapter") in ("openai_compatible", "openai")
        and os.environ.get(p.get("api_key_env") or "")
    ]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: p.get("priority", 99))[0]


def llm_answer(settings, question: str, rows: list) -> str | None:
    cfg = llm_config(settings)
    if cfg is None:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None
    client = OpenAI(
        api_key=os.environ[cfg["api_key_env"]],
        base_url=cfg.get("base_url") or None,
        timeout=cfg.get("timeout_seconds", 45),
    )
    context = "\n\n".join(
        f"[S{i}] {r['title']} (page {r['page_start']}-{r['page_end']})\n{r['text']}"
        for i, r in enumerate(rows, 1)
    )
    resp = client.chat.completions.create(
        model=cfg["model"],
        temperature=0.1,
        max_tokens=min(2048, cfg.get("max_output_tokens", 2048)),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an Indian agricultural extension assistant. Answer ONLY from the "
                    "numbered sources. Cite every factual sentence like [S1]. If the sources do not "
                    "contain the answer, reply exactly: INSUFFICIENT_EVIDENCE. Never invent doses, "
                    "chemical names, or registration numbers."
                ),
            },
            {"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def show(rows: list, args: argparse.Namespace) -> None:
    for i, r in enumerate(rows, 1):
        heading = " > ".join(r["heading_path_list"]) or "-"
        pages = "-" if r["page_start"] is None else (
            f"{r['page_start']}" if r["page_start"] == r["page_end"] else f"{r['page_start']}-{r['page_end']}"
        )
        print(f"\n[{i}] score={r['score']:.4f}  {r['title']}")
        print(f"    uri={r['source_uri']}  pages={pages}  heading={heading}")
        snippet = r["text"] if args.full else r["text"][: args.snippet]
        print(f"    {snippet}{'' if args.full else ' ...'}")
    print()


def run_query(args, settings, dense, sparse, store, embedder, lexicon, conn, question: str) -> None:
    print(f"\nQ: {question}")
    cands, level = retrieve(args, settings, dense, sparse, store, embedder, question, lexicon)
    if not cands:
        print("  no candidates -> abstain (insufficient evidence)")
        return

    top = cands[: settings.retrieval.rerank_top_n]
    raw = chunk_texts(conn, [c.chunk_id for c in top])
    rows = []
    for c in top:
        r = raw.get(c.chunk_id)
        if r is None:
            continue
        rows.append(
            {
                "id": c.chunk_id,
                "text": r["text"],
                "title": r["title"] or "(untitled)",
                "source_uri": r["source_uri"],
                "page_start": r["page_start"],
                "page_end": r["page_end"],
                "heading_path_list": json.loads(r["heading_path"] or "[]"),
                "score": c.fused_score,
            }
        )
    rows = rerank(args, settings, question, rows)
    rows = rows[: settings.retrieval.final_top_k]

    print(f"\nTop {len(rows)} evidence (filter level: {level})")
    show(rows, args)

    if args.llm:
        answer = llm_answer(settings, question, rows)
        if answer is None:
            print("LLM unavailable (no enabled openai-compatible provider with an API key set).")
            print("Set e.g. DEEPSEEK_API_KEY / OPENAI_API_KEY, or run without --llm.")
        elif "INSUFFICIENT_EVIDENCE" in answer:
            print("ANSWER: insufficient evidence — abstaining.")
        else:
            print("ANSWER:\n" + answer)


def main(args: argparse.Namespace) -> int:
    settings = load_settings()
    if not MANIFEST_PATH.exists():
        print("error: no local index. Run: python scripts/local_rag_build.py --data data/raw/icar",
              file=sys.stderr)
        return 2
    manifest = load_manifest(MANIFEST_PATH)
    print(f"index: {manifest['documents']} docs, {manifest['child_chunks']} vectors, "
          f"{manifest['embedding_model']} ({manifest['dimension']}-d)")

    dense, sparse, store, conn = load_index(settings)
    embedder = SentenceTransformerEmbedding(settings.embedding)
    _, _, lexicon = build_components(settings)

    if args.interactive:
        print("\nType a question, blank line or Ctrl-C to quit.")
        while True:
            try:
                q = input("\nQ> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            run_query(args, settings, dense, sparse, store, embedder, lexicon, conn, q)
        return 0

    if not args.question:
        print("error: pass a question or --interactive", file=sys.stderr)
        return 2
    run_query(args, settings, dense, sparse, store, embedder, lexicon, conn,
              " ".join(args.question))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="*", help="the question to ask")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--llm", action="store_true", help="synthesise an answer with a configured LLM")
    p.add_argument("--rerank", action="store_true", help="rerank with bge-reranker-v2-m3 (downloads ~570 MB)")
    p.add_argument("--rerank-device", default="cpu")
    p.add_argument("--crop", nargs="*", default=[])
    p.add_argument("--state", nargs="*", default=[])
    p.add_argument("--season", nargs="*", default=[])
    p.add_argument("--source-type", nargs="*", default=[])
    p.add_argument("--doc-type", nargs="*", default=[])
    p.add_argument("--min-year", type=int, default=None)
    p.add_argument("--dense-top-k", type=int, default=50)
    p.add_argument("--sparse-top-k", type=int, default=50)
    p.add_argument("--show", type=int, default=None, help="(reserved) number of passages to display")
    p.add_argument("--snippet", type=int, default=420)
    p.add_argument("--full", action="store_true", help="print full chunk text")
    raise SystemExit(main(p.parse_args()))
