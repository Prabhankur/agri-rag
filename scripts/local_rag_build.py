#!/usr/bin/env python
"""Build a local (Postgres-free) vector database from plain-text documents.

Uses the project's own chunker, bge-m3 embedding provider, FAISS HNSW index and BM25 index.
Artefacts land in ``indexes/local/``:

    dense.faiss      FAISS IndexIDMap2(IndexHNSWFlat) over child chunks
    sparse/          BM25 corpus
    chunks.sqlite3   chunk text + metadata (stands in for Postgres)
    manifest.json    build parameters and counts

Examples
--------
    python scripts/local_rag_build.py --data data/raw/icar
    python scripts/local_rag_build.py --data data/raw/icar --limit-files 5      # smoke test
    EMBEDDING__DEVICE=cuda python scripts/local_rag_build.py --data data/raw/icar
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _local_rag import (  # noqa: E402
    DB_PATH,
    LOCAL_DIR,
    build_components,
    load_settings,
    load_sidecar,
    open_db,
    publication_year,
    save_manifest,
    text_to_parsed,
)
from app.domain.enums import ChunkKind, DocumentType, SourceType  # noqa: E402
from app.domain.models import ChunkMeta  # noqa: E402
from app.embeddings.providers.sentence_transformer import (  # noqa: E402
    SentenceTransformerEmbedding,
)
from app.ingestion.chunkers.base import build_index_text  # noqa: E402
from app.retrieval.dense.faiss_index import FaissHNSWIndex  # noqa: E402
from app.retrieval.filters import ChunkMetadataStore  # noqa: E402
from app.retrieval.sparse.bm25_index import BM25Index  # noqa: E402


def iter_documents(root: Path, pattern: str, limit: int | None):
    files = sorted(p for p in root.rglob(pattern) if p.is_file() and not p.name.endswith(".meta.json"))
    if limit:
        files = files[:limit]
    yield from files


def main(args: argparse.Namespace) -> int:
    settings = load_settings()
    emb_settings = settings.embedding.model_copy(
        update={"device": args.device or settings.embedding.device, "batch_size": args.batch_size}
    )
    embedder = SentenceTransformerEmbedding(emb_settings)
    chunker, tokenizer, _ = build_components(settings)

    root = Path(args.data).resolve()
    if not root.exists():
        print(f"error: {root} does not exist", file=sys.stderr)
        return 2

    conn = open_db(reset=True)
    t0 = time.perf_counter()

    next_chunk_id = 1
    next_doc_id = 1
    child_ids: list[int] = []
    child_texts: list[str] = []
    metas: list[ChunkMeta] = []
    per_collection: dict[str, int] = {}
    skipped = 0
    docs = 0

    for path in iter_documents(root, args.pattern, args.limit_files):
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            print(f"skip (not utf-8): {path.name}")
            skipped += 1
            continue
        if len(text) < settings.ingestion.min_text_chars:
            skipped += 1
            continue

        sidecar = load_sidecar(path)
        title = (sidecar.get("title") or path.stem)[:500]
        parsed = text_to_parsed(text, title)
        if not parsed.sections:
            skipped += 1
            continue
        drafts = chunker.chunk(parsed)
        if not drafts:
            skipped += 1
            continue

        collection = path.parent.name
        doc_id = next_doc_id
        next_doc_id += 1
        pub_date = sidecar.get("publication_date")
        year = publication_year(pub_date)
        source_type = sidecar.get("source_type", SourceType.ICAR.value)
        document_type = sidecar.get("document_type", DocumentType.GENERAL.value)
        language = sidecar.get("language", "en")
        conn.execute(
            "INSERT INTO documents (id, collection, source_uri, title, publisher, publication_date,"
            " source_type, document_type, language, page_count) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                doc_id,
                collection,
                sidecar.get("original_url") or f"file://{path.name}",
                title,
                sidecar.get("publisher"),
                str(pub_date) if pub_date else None,
                str(source_type),
                str(document_type),
                str(language),
                None,
            ),
        )
        per_collection[collection] = per_collection.get(collection, 0) + 1

        # parent ordinal -> assigned chunk id, so children can point at their parent
        ordinal_to_id: dict[int, int] = {}
        rows = []
        for draft in drafts:
            chunk_id = next_chunk_id
            next_chunk_id += 1
            parent_id = None
            if draft.kind == ChunkKind.CHILD and draft.parent_ordinal is not None:
                parent_id = ordinal_to_id.get(draft.parent_ordinal)
            if draft.kind == ChunkKind.PARENT:
                ordinal_to_id[draft.ordinal] = chunk_id

            crops = tuple(sorted(draft.entities.crops))
            states = tuple(sorted(draft.entities.locations))
            seasons = tuple(sorted(draft.entities.seasons))
            pests = tuple(sorted(draft.entities.pests | draft.entities.diseases))

            rows.append(
                (
                    chunk_id,
                    doc_id,
                    parent_id,
                    draft.kind.value,
                    draft.ordinal,
                    draft.text,
                    json.dumps(draft.heading_path, ensure_ascii=False),
                    draft.page_start,
                    draft.page_end,
                    draft.token_count,
                    json.dumps(crops),
                    json.dumps(states),
                    json.dumps(seasons),
                    json.dumps(pests),
                    int(draft.is_recommendation_block),
                    int(draft.contains_table),
                    json.dumps(draft.flags),
                )
            )
            if draft.kind == ChunkKind.CHILD:
                child_ids.append(chunk_id)
                child_texts.append(build_index_text(title, draft.heading_path, draft.text))
                metas.append(
                    ChunkMeta(
                        chunk_id=chunk_id,
                        document_id=doc_id,
                        parent_id=parent_id,
                        source_type=str(source_type),
                        document_type=str(document_type),
                        crops=crops,
                        states=states,
                        seasons=seasons,
                        pests=pests,
                        diseases=(),
                        publication_year=year,
                        language=str(language),
                    )
                )
        conn.executemany(
            "INSERT INTO chunks (id, document_id, parent_id, kind, ordinal, text, heading_path,"
            " page_start, page_end, token_count, crops, states, seasons, pests,"
            " is_recommendation_block, contains_table, flags)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        docs += 1
        print(f"[{docs}] {path.name}: {len(drafts)} chunks ({len(child_ids)} children total)")

    conn.commit()
    if not child_ids:
        print("error: no chunks produced", file=sys.stderr)
        return 1

    print(f"\nEmbedding {len(child_ids)} child chunks with {emb_settings.model_name}"
          f" on {emb_settings.device} ...")
    vectors: list[np.ndarray] = []
    step = args.embed_batch
    for start in range(0, len(child_texts), step):
        batch = child_texts[start : start + step]
        vectors.append(np.asarray(embedder.embed_documents(batch), dtype=np.float32))
        done = min(start + step, len(child_texts))
        print(f"  embedded {done}/{len(child_texts)}")
    matrix = np.vstack(vectors)
    if matrix.shape[1] != emb_settings.dimension:
        print(f"error: model dim {matrix.shape[1]} != configured {emb_settings.dimension}", file=sys.stderr)
        return 1

    ids_arr = np.asarray(child_ids, dtype=np.int64)
    dense = FaissHNSWIndex.create(
        emb_settings.dimension,
        m=settings.index.hnsw_m,
        ef_construction=settings.index.hnsw_ef_construction,
        ef_search=settings.index.hnsw_ef_search,
    )
    dense.add(ids_arr, matrix)

    print("Building BM25 ...")
    sparse = BM25Index.build(child_ids, child_texts, tokenizer)

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)
    dense.save(LOCAL_DIR / "dense.faiss")
    sparse.save(LOCAL_DIR / "sparse")

    save_manifest(
        {
            "version": 1,
            "embedding_model": emb_settings.model_name,
            "dimension": int(matrix.shape[1]),
            "device": emb_settings.device,
            "hnsw": {
                "m": settings.index.hnsw_m,
                "ef_construction": settings.index.hnsw_ef_construction,
                "ef_search": settings.index.hnsw_ef_search,
            },
            "documents": docs,
            "chunks_total": next_chunk_id - 1,
            "child_chunks": len(child_ids),
            "skipped_files": skipped,
            "per_collection": per_collection,
            "chunking": {
                "child_target_tokens": settings.chunking.child_target_tokens,
                "child_max_tokens": settings.chunking.child_max_tokens,
                "child_overlap_tokens": settings.chunking.child_overlap_tokens,
                "parent_max_tokens": settings.chunking.parent_max_tokens,
            },
        }
    )

    meta = ChunkMetadataStore(metas)
    print(
        f"\nDone in {time.perf_counter() - t0:.1f}s\n"
        f"  documents : {docs}\n"
        f"  vectors   : {dense.ntotal} (metadata store: {len(meta)})\n"
        f"  bm25 docs : {len(sparse)}\n"
        f"  index dir : {LOCAL_DIR.resolve()}\n"
        f"  database  : {DB_PATH.resolve()}"
    )
    conn.close()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/raw/icar", help="root directory of .txt documents")
    p.add_argument("--pattern", default="*.txt", help="glob pattern (default *.txt)")
    p.add_argument("--limit-files", type=int, default=None, help="only the first N files (smoke test)")
    p.add_argument("--device", default=None, help="cpu | cuda | mps (overrides EMBEDDING__DEVICE)")
    p.add_argument("--batch-size", type=int, default=16, help="model batch size")
    p.add_argument("--embed-batch", type=int, default=256, help="chunks embedded per progress step")
    raise SystemExit(main(p.parse_args()))
