"""Shared helpers for the Postgres-free local RAG (build + chat).

Reuses the project's own retrieval stack unchanged:

* ``HierarchicalChunker`` + ``AgriLexicon``      -> parent/child chunking
* ``SentenceTransformerEmbedding`` (bge-m3)      -> 1024-d dense vectors
* ``FaissHNSWIndex``                            -> HNSW, inner product on L2-normalised vectors
* ``BM25Index`` + ``AgriTokenizer``             -> lexical side
* ``ChunkMetadataStore`` + ``MetadataFilter``   -> strict/soft filter ladder
* ``reciprocal_rank_fusion``                    -> rank fusion

Postgres is replaced by a single SQLite file holding chunk text and metadata; the on-disk
FAISS/BM25 artefacts play the same role they do in ``app/retrieval/index_manager.py``.
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import Settings
from app.domain.enums import BlockKind, ChunkKind
from app.domain.models import Block, ChunkMeta, MetadataFilter, ParsedDocument
from app.ingestion.chunkers.base import build_index_text
from app.ingestion.chunkers.hierarchical import HierarchicalChunker
from app.ingestion.chunkers.text_utils import HeuristicTokenCounter
from app.ingestion.enrichment.lexicon import AgriLexicon
from app.ingestion.parsers.base import build_sections
from app.retrieval.dense.faiss_index import FaissHNSWIndex
from app.retrieval.filters import ChunkMetadataStore
from app.retrieval.sparse.bm25_index import BM25Index
from app.retrieval.sparse.tokenizer import AgriTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]

LOCAL_DIR = _REPO_ROOT / "indexes" / "local"
DB_PATH = LOCAL_DIR / "chunks.sqlite3"
MANIFEST_PATH = LOCAL_DIR / "manifest.json"

_PAGE_MARKER = re.compile(r"^---\s*Page\s+(\d+)\s*---\s*$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    collection TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    title TEXT,
    publisher TEXT,
    publication_date TEXT,
    source_type TEXT NOT NULL DEFAULT 'icar',
    document_type TEXT NOT NULL DEFAULT 'general',
    language TEXT NOT NULL DEFAULT 'en',
    page_count INTEGER
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id INTEGER,
    kind TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    token_count INTEGER NOT NULL,
    crops TEXT NOT NULL DEFAULT '[]',
    states TEXT NOT NULL DEFAULT '[]',
    seasons TEXT NOT NULL DEFAULT '[]',
    pests TEXT NOT NULL DEFAULT '[]',
    is_recommendation_block INTEGER NOT NULL DEFAULT 0,
    contains_table INTEGER NOT NULL DEFAULT 0,
    flags TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS ix_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS ix_chunks_parent ON chunks(parent_id);
"""


# --------------------------------------------------------------------------- settings
def load_settings() -> Settings:
    """Settings built from defaults + ``.env`` (never requires a reachable database)."""
    return Settings()


def build_components(settings: Settings) -> tuple[HierarchicalChunker, AgriTokenizer, AgriLexicon]:
    lexicon = AgriLexicon.load(settings.paths.lexicon_file)
    chunker = HierarchicalChunker(settings.chunking, HeuristicTokenCounter(), lexicon)
    return chunker, AgriTokenizer(), lexicon


# --------------------------------------------------------------------------- parsing
def text_to_parsed(text: str, title: str | None) -> ParsedDocument:
    """Convert a plain-text dump into structured blocks, honouring ``--- Page N ---`` markers.

    Each page becomes a level-2 heading, which keeps ``page_start``/``page_end`` accurate for
    citations and stops a 200-page report from collapsing into one enormous section.
    """
    blocks: list[Block] = []
    page: int | None = None
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        para = " ".join(buf).strip()
        buf.clear()
        if para:
            blocks.append(Block(BlockKind.PARAGRAPH, para, page=page))

    for line in text.splitlines():
        stripped = line.strip()
        m = _PAGE_MARKER.match(stripped)
        if m:
            flush()
            page = int(m.group(1))
            blocks.append(Block(BlockKind.HEADING, f"Page {page}", page=page, level=2))
            continue
        if not stripped:
            flush()
            continue
        buf.append(stripped)
    flush()
    return ParsedDocument(title=title, sections=build_sections(blocks))


def publication_year(value: str | None) -> int | None:
    if not value:
        return None
    m = re.match(r"(\d{4})", str(value))
    if not m:
        return None
    year = int(m.group(1))
    return year if 1900 <= year <= date.today().year + 1 else None


def load_sidecar(path: Path) -> dict[str, Any]:
    sidecar = path.with_name(path.name + ".meta.json")
    if not sidecar.exists():
        return {}
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


# --------------------------------------------------------------------------- persistence
def open_db(path: Path = DB_PATH, *, reset: bool = False) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    if reset and path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def save_manifest(manifest: dict[str, Any], path: Path = MANIFEST_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metas(conn: sqlite3.Connection) -> list[ChunkMeta]:
    """Rebuild the in-memory ``ChunkMeta`` projection from SQLite (children only)."""
    rows = conn.execute(
        """
        SELECT c.id, c.document_id, c.parent_id, c.crops, c.states, c.seasons, c.pests,
               d.source_type, d.document_type, d.publication_date, d.language
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.kind = 'child'
        """
    ).fetchall()

    def _tup(value: str | None) -> tuple[str, ...]:
        try:
            data = json.loads(value) if value else []
        except json.JSONDecodeError:
            return ()
        return tuple(str(x) for x in data)

    metas: list[ChunkMeta] = []
    for r in rows:
        metas.append(
            ChunkMeta(
                chunk_id=r["id"],
                document_id=r["document_id"],
                parent_id=r["parent_id"],
                source_type=r["source_type"],
                document_type=r["document_type"],
                crops=_tup(r["crops"]),
                states=_tup(r["states"]),
                seasons=_tup(r["seasons"]),
                pests=_tup(r["pests"]),
                diseases=(),
                publication_year=publication_year(r["publication_date"]),
                language=r["language"],
            )
        )
    return metas


def load_index(
    settings: Settings,
) -> tuple[FaissHNSWIndex, BM25Index, ChunkMetadataStore, sqlite3.Connection]:
    dense = FaissHNSWIndex.load(LOCAL_DIR / "dense.faiss", ef_search=settings.index.hnsw_ef_search)
    sparse = BM25Index.load(LOCAL_DIR / "sparse", AgriTokenizer())
    conn = open_db()
    metas = load_metas(conn)
    return dense, sparse, ChunkMetadataStore(metas), conn


def chunk_texts(conn: sqlite3.Connection, chunk_ids: list[int]) -> dict[int, sqlite3.Row]:
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" * len(chunk_ids))
    rows = conn.execute(
        f"""SELECT c.id, c.parent_id, c.text, c.heading_path, c.page_start, c.page_end,
                   c.flags, d.title, d.source_uri, d.publisher, d.publication_date
            FROM chunks c JOIN documents d ON d.id = c.document_id
            WHERE c.id IN ({placeholders})""",
        chunk_ids,
    ).fetchall()
    return {r["id"]: r for r in rows}


def parent_text(conn: sqlite3.Connection, parent_id: int | None) -> str | None:
    if parent_id is None:
        return None
    row = conn.execute("SELECT text FROM chunks WHERE id = ?", (parent_id,)).fetchone()
    return row["text"] if row else None


# --------------------------------------------------------------------------- filtering
def allowed_ids(store: ChunkMetadataStore, flt: MetadataFilter, mode: str) -> np.ndarray | None:
    if flt.is_empty():
        return None
    return store.allowed_ids(flt, mode=mode)


__all__ = [
    "LOCAL_DIR",
    "DB_PATH",
    "MANIFEST_PATH",
    "allowed_ids",
    "build_components",
    "build_index_text",
    "chunk_texts",
    "load_index",
    "load_manifest",
    "load_metas",
    "load_settings",
    "load_sidecar",
    "open_db",
    "parent_text",
    "publication_year",
    "save_manifest",
    "text_to_parsed",
    "ChunkKind",
    "MetadataFilter",
]
