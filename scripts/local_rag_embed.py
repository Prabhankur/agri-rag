#!/usr/bin/env python
"""Resumable embedding + index finalisation for the local vector database.

Splits the build into two independent, restartable phases:

1. ``embed``    - embeds every child chunk from ``chunks.sqlite3`` into a memory-mapped
                  ``vectors.npy``. Progress is flushed every batch, so an interrupted run
                  resumes instead of starting over.
2. ``finalize`` - builds ``dense.faiss`` (HNSW) and the BM25 files from the finished matrix.

Running with no arguments does both, skipping whichever is already complete.

    python scripts/local_rag_embed.py                 # resume embed, then finalize
    python scripts/local_rag_embed.py --phase embed     # only embed
    python scripts/local_rag_embed.py --phase finalize  # only build indexes
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _local_rag import (  # noqa: E402
    DB_PATH,
    LOCAL_DIR,
    load_settings,
    save_manifest,
)
from app.embeddings.providers.sentence_transformer import (  # noqa: E402
    SentenceTransformerEmbedding,
)
from app.ingestion.chunkers.base import build_index_text  # noqa: E402
from app.retrieval.dense.faiss_index import FaissHNSWIndex  # noqa: E402
from app.retrieval.sparse.bm25_index import BM25Index  # noqa: E402

VECTORS = LOCAL_DIR / "vectors.npy"
IDS = LOCAL_DIR / "vector_ids.npy"
PROGRESS = LOCAL_DIR / "embed_progress.json"


def child_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT c.id, c.text, c.heading_path, d.title
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.kind = 'child'
        ORDER BY c.id
        """
    ).fetchall()


def load_progress(total: int) -> int:
    if not PROGRESS.exists() or not VECTORS.exists():
        return 0
    try:
        done = int(json.loads(PROGRESS.read_text(encoding="utf-8"))["done"])
    except (OSError, ValueError, KeyError):
        return 0
    if done > total:
        return 0
    return done


def save_progress(done: int, total: int) -> None:
    PROGRESS.write_text(json.dumps({"done": done, "total": total}), encoding="utf-8")


def phase_embed(args: argparse.Namespace, settings) -> int:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = child_rows(conn)
    total = len(rows)
    if total == 0:
        print("error: no child chunks in the database", file=sys.stderr)
        return 2

    emb = settings.embedding.model_copy(
        update={
            "device": args.device,
            "batch_size": args.batch_size,
            "max_seq_length": args.max_seq_length,
        }
    )
    dim = emb.dimension

    done = load_progress(total)
    if done == 0:
        # Fresh start: allocate the memmap and record the id order it corresponds to.
        matrix = np.lib.format.open_memmap(VECTORS, mode="w+", dtype=np.float32, shape=(total, dim))
        np.save(IDS, np.asarray([r["id"] for r in rows], dtype=np.int64))
        del matrix
        print(f"allocated {VECTORS.name}: {total} x {dim} float32 "
              f"({total * dim * 4 / 1e9:.2f} GB)")
    else:
        print(f"resuming at {done}/{total}")

    if done >= total:
        print("embedding already complete")
        return 0

    embedder = SentenceTransformerEmbedding(emb)
    texts_all = [
        build_index_text(r["title"], json.loads(r["heading_path"] or "[]"), r["text"])
        for r in rows
    ]

    matrix = np.lib.format.open_memmap(VECTORS, mode="r+")
    t0 = time.time()
    last_flush = time.time()
    for start in range(done, total, args.chunk):
        stop = min(start + args.chunk, total)
        vecs = embedder.embed_documents(texts_all[start:stop])
        matrix[start:stop] = np.asarray(vecs, dtype=np.float32)
        matrix.flush()
        save_progress(stop, total)
        rate = (stop - done) / max(time.time() - t0, 1e-9)
        eta = (total - stop) / max(rate, 1e-9)
        if time.time() - last_flush > 5 or stop == total:
            print(f"  {stop}/{total} ({100 * stop / total:.1f}%) "
                  f"{rate:.1f} chunks/s  ETA {eta / 60:.1f} min", flush=True)
            last_flush = time.time()

    del matrix
    print(f"embedding complete in {(time.time() - t0) / 60:.1f} min")
    return 0


def phase_finalize(args: argparse.Namespace, settings) -> int:
    if not PROGRESS.exists() or not VECTORS.exists():
        print("error: run the embed phase first", file=sys.stderr)
        return 2
    progress = json.loads(PROGRESS.read_text(encoding="utf-8"))
    total = int(progress["total"])
    done = int(progress["done"])
    if done < total:
        print(f"error: embedding incomplete ({done}/{total}); rerun to resume", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    matrix = np.load(VECTORS, mmap_mode="r")
    ids = np.load(IDS)
    if matrix.shape != (total, settings.embedding.dimension):
        print(f"error: vector matrix {matrix.shape} unexpected", file=sys.stderr)
        return 1

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = child_rows(conn)
    texts = [
        build_index_text(r["title"], json.loads(r["heading_path"] or "[]"), r["text"])
        for r in rows
    ]

    print(f"building FAISS HNSW over {total} vectors ...")
    dense = FaissHNSWIndex.create(
        settings.embedding.dimension,
        m=settings.index.hnsw_m,
        ef_construction=settings.index.hnsw_ef_construction,
        ef_search=settings.index.hnsw_ef_search,
    )
    dense.add(ids, np.asarray(matrix, dtype=np.float32))

    print("building BM25 ...")
    from app.retrieval.sparse.tokenizer import AgriTokenizer

    sparse = BM25Index.build(ids.tolist(), texts, AgriTokenizer())

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    # Clear artefacts from any earlier (smaller) build before writing the full index.
    for stale in (LOCAL_DIR / "dense.faiss", LOCAL_DIR / "manifest.json"):
        stale.unlink(missing_ok=True)
    shutil.rmtree(LOCAL_DIR / "sparse", ignore_errors=True)
    dense.save(LOCAL_DIR / "dense.faiss")
    sparse.save(LOCAL_DIR / "sparse")

    doc_stats = conn.execute(
        "SELECT collection, COUNT(*) AS n FROM documents GROUP BY collection ORDER BY collection"
    ).fetchall()
    save_manifest(
        {
            "version": 1,
            "embedding_model": settings.embedding.model_name,
            "dimension": settings.embedding.dimension,
            "device": args.device,
            "hnsw": {
                "m": settings.index.hnsw_m,
                "ef_construction": settings.index.hnsw_ef_construction,
                "ef_search": settings.index.hnsw_ef_search,
            },
            "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "chunks_total": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "child_chunks": total,
            "per_collection": {r["collection"]: r["n"] for r in doc_stats},
            "vectors": int(dense.ntotal),
            "bm25_docs": len(sparse),
            "chunking": {
                "child_target_tokens": settings.chunking.child_target_tokens,
                "child_max_tokens": settings.chunking.child_max_tokens,
                "child_overlap_tokens": settings.chunking.child_overlap_tokens,
                "parent_max_tokens": settings.chunking.parent_max_tokens,
            },
            "built_seconds": round(time.perf_counter() - t0, 1),
        },
        LOCAL_DIR / "manifest.json",
    )
    print(
        f"finalize done in {time.perf_counter() - t0:.1f}s\n"
        f"  vectors   : {dense.ntotal}\n"
        f"  bm25 docs : {len(sparse)}\n"
        f"  index dir : {LOCAL_DIR}"
    )
    return 0


def main(args: argparse.Namespace) -> int:
    settings = load_settings()
    settings.embedding.model_name = args.model or settings.embedding.model_name
    if args.phase in ("embed", "all"):
        rc = phase_embed(args, settings)
        if rc != 0:
            return rc
    if args.phase in ("finalize", "all"):
        return phase_finalize(args, settings)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=["embed", "finalize", "all"], default="all")
    p.add_argument("--model", default=None, help="model name or local path")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-length", type=int, default=512)
    p.add_argument("--chunk", type=int, default=2048, help="vectors written per checkpoint")
    raise SystemExit(main(p.parse_args()))
