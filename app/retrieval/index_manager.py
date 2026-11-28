"""Versioned, crash-safe management of the dense (FAISS) and sparse (BM25) indexes.

Consistency model
-----------------
* **Postgres is the source of truth** for chunks, metadata and vectors (``chunk_embeddings``).
  The on-disk indexes are *derived* artefacts and can always be rebuilt from Postgres without
  re-embedding.
* Every build produces a new **immutable version directory** ``indexes/v000042/`` containing
  ``dense.faiss``, the BM25 files, ``meta.json`` and a ``manifest.json`` with SHA-256 checksums.
  Builds are written to a temp directory and atomically renamed, then the ``index_versions`` row
  is marked READY and made active in a single transaction.
* **Recovery:** on startup the active version is loaded and checksum-verified; if it is missing
  or corrupt, older READY versions are tried; if none works, a full rebuild from Postgres runs.
  Afterwards the loaded index is reconciled with Postgres (new/removed chunks → incremental build).
* **Incremental builds** clone the previous HNSW graph and add only new vectors; deactivated
  chunks are tombstoned (absent from ``meta.json`` → filtered at query time). A full rebuild is
  forced when tombstones exceed ``rebuild_tombstone_ratio`` or the embedding model changed.
* **Multi-process safety:** a Postgres advisory lock serialises builds across API workers and
  CLI scripts; workers poll the active version and hot-swap when it changes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import text

from app.core.config import Settings
from app.core.exceptions import ConflictError, IndexCorruptedError, IndexNotReadyError
from app.core.logging import get_logger
from app.core.observability import INDEX_BUILD_SECONDS, INDEX_VECTORS, INDEX_VERSION
from app.database.repositories import ChunkRepository, EmbeddingRepository, IndexVersionRepository
from app.database.session import Database
from app.domain.enums import IndexStatus
from app.domain.models import ChunkMeta
from app.ingestion.chunkers.base import build_index_text
from app.retrieval.dense.faiss_index import FaissHNSWIndex
from app.retrieval.filters import ChunkMetadataStore
from app.retrieval.sparse.bm25_index import BM25Index
from app.retrieval.sparse.tokenizer import AgriTokenizer

log = get_logger(__name__)

_ADVISORY_LOCK_KEY = 72_310_001  # arbitrary constant identifying "index build"


@dataclass(slots=True)
class IndexBundle:
    version: int
    dense: FaissHNSWIndex
    sparse: BM25Index
    meta: ChunkMetadataStore
    manifest: dict[str, Any]


@dataclass(slots=True)
class BuildResult:
    version: int
    build_type: str
    vector_count: int
    tombstone_count: int
    bm25_doc_count: int
    seconds: float


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class IndexManager:
    def __init__(self, db: Database, settings: Settings, tokenizer: AgriTokenizer) -> None:
        self.db = db
        self.settings = settings
        self.tokenizer = tokenizer
        self.root = settings.paths.index_dir
        self._bundle: IndexBundle | None = None
        self._build_lock = asyncio.Lock()
        self._last_reload_check = 0.0

    # ------------------------------------------------------------------ access
    @property
    def bundle(self) -> IndexBundle | None:
        return self._bundle

    def require(self) -> IndexBundle:
        if self._bundle is None:
            raise IndexNotReadyError("Search index is not loaded yet; ingest documents or wait for recovery")
        return self._bundle

    # ------------------------------------------------------------------ locking
    @asynccontextmanager
    async def _advisory_lock(self):  # type: ignore[no-untyped-def]
        async with self.db.engine.connect() as conn:
            got = await conn.scalar(text("SELECT pg_try_advisory_lock(:k)"), {"k": _ADVISORY_LOCK_KEY})
            if not got:
                raise ConflictError("Another index build is in progress")
            try:
                yield
            finally:
                await conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _ADVISORY_LOCK_KEY})
                await conn.commit()

    # ------------------------------------------------------------------ build
    async def build(self, *, full: bool = False, reason: str = "") -> BuildResult:
        async with self._build_lock, self._advisory_lock():
            return await self._build(full=full, reason=reason)

    async def _collect_rows(self) -> tuple[list[ChunkMeta], list[int], list[str]]:
        metas: list[ChunkMeta] = []
        ids: list[int] = []
        texts: list[str] = []
        async with self.db.session() as s:
            async for batch in ChunkRepository(s).iter_index_rows():
                for r in batch:
                    ents = r["entities"] or {}
                    pub = r["publication_date"]
                    metas.append(
                        ChunkMeta(
                            chunk_id=r["id"],
                            document_id=r["document_id"],
                            parent_id=r["parent_id"],
                            source_type=r["source_type"],
                            document_type=r["document_type"],
                            crops=tuple(r["crops"] or ()),
                            states=tuple(r["states"] or ()),
                            seasons=tuple(r["seasons"] or ()),
                            pests=tuple(ents.get("pests") or ()),
                            diseases=tuple(ents.get("diseases") or ()),
                            publication_year=pub.year if pub else None,
                            language=r["language"] or "en",
                        )
                    )
                    ids.append(r["id"])
                    # BM25 text = contextual header + chunk + canonical entity names, so a Hindi
                    # or romanised query expanded to canonical names can still match.
                    canon = " ".join(" ".join(v) for v in ents.values() if v)
                    texts.append(build_index_text(r["title"], r["heading_path"], r["text"]) + "\n" + canon)
        return metas, ids, texts

    async def _load_vectors(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        model = self.settings.embedding.model_name
        found_ids: list[int] = []
        vecs: list[np.ndarray] = []
        for start in range(0, len(ids), 2000):
            batch = ids[start : start + 2000].tolist()
            async with self.db.session() as s:
                got = await EmbeddingRepository(s).get_vectors(model, batch)
            for cid in batch:
                if cid in got:
                    found_ids.append(cid)
                    vecs.append(got[cid])
        if len(found_ids) < len(ids):
            log.warning("vectors_missing", missing=len(ids) - len(found_ids), model=model)
        dim = self.settings.embedding.dimension
        arr = np.stack(vecs).astype(np.float32) if vecs else np.zeros((0, dim), np.float32)
        return np.asarray(found_ids, dtype=np.int64), arr

    async def _build(self, *, full: bool, reason: str) -> BuildResult:
        t0 = time.perf_counter()
        cfg = self.settings
        metas, ids, texts = await self._collect_rows()
        active_ids = np.asarray(ids, dtype=np.int64)
        current = self._bundle

        build_type = "full"
        parent_version = None
        tombstones = 0
        if not full and current is not None and self._compatible(current.manifest):
            existing = current.dense.ids()
            tombstones = int(np.setdiff1d(existing, active_ids, assume_unique=True).size)
            total = max(len(existing), 1)
            if tombstones / total <= cfg.index.rebuild_tombstone_ratio:
                build_type, parent_version = "incremental", current.version

        async with self.db.session() as s:
            repo = IndexVersionRepository(s)
            version = await repo.next_version()
            final_dir = self.root / f"v{version:06d}"
            await repo.create(
                version=version,
                build_type=build_type,
                parent_version=parent_version,
                embedding_model=cfg.embedding.model_name,
                dimension=cfg.embedding.dimension,
                path=str(final_dir),
            )
        log.info("index_build_started", version=version, build_type=build_type, reason=reason)

        try:
            if build_type == "incremental":
                assert current is not None
                dense = current.dense.clone()
                new_ids = np.setdiff1d(active_ids, dense.ids(), assume_unique=True)
                add_ids, add_vecs = await self._load_vectors(new_ids)
                await asyncio.to_thread(dense.add, add_ids, add_vecs)
            else:
                tombstones = 0
                dense = FaissHNSWIndex.create(
                    cfg.embedding.dimension,
                    m=cfg.index.hnsw_m,
                    ef_construction=cfg.index.hnsw_ef_construction,
                    ef_search=cfg.index.hnsw_ef_search,
                )
                add_ids, add_vecs = await self._load_vectors(active_ids)
                await asyncio.to_thread(dense.add, add_ids, add_vecs)
            sparse = await asyncio.to_thread(BM25Index.build, ids, texts, self.tokenizer)
            meta = ChunkMetadataStore(metas)
            manifest = {
                "version": version,
                "build_type": build_type,
                "parent_version": parent_version,
                "embedding_model": cfg.embedding.model_name,
                "dimension": cfg.embedding.dimension,
                "hnsw": {"m": cfg.index.hnsw_m, "ef_construction": cfg.index.hnsw_ef_construction},
                "vector_count": dense.ntotal,
                "tombstone_count": tombstones,
                "bm25_doc_count": len(sparse),
                "active_chunks": len(meta),
                "max_chunk_id": int(active_ids.max()) if len(active_ids) else None,
                "created_at": datetime.now(UTC).isoformat(),
            }
            manifest_sha = await asyncio.to_thread(self._write_version_dir, final_dir, dense, sparse, metas, manifest)
        except Exception as exc:
            async with self.db.session() as s:
                await IndexVersionRepository(s).mark(version, IndexStatus.FAILED, error=repr(exc))
            log.exception("index_build_failed", version=version)
            raise

        async with self.db.session() as s:
            repo = IndexVersionRepository(s)
            row = await repo.get(version)
            assert row is not None
            row.vector_count = dense.ntotal
            row.tombstone_count = tombstones
            row.bm25_doc_count = len(sparse)
            row.max_chunk_id = manifest["max_chunk_id"]
            row.manifest_sha256 = manifest_sha
            await repo.activate(version)

        self._swap(IndexBundle(version, dense, sparse, meta, manifest))
        await self._retire_old_versions()
        seconds = time.perf_counter() - t0
        INDEX_BUILD_SECONDS.labels(build_type).observe(seconds)
        log.info("index_build_complete", version=version, build_type=build_type,
                 vectors=dense.ntotal, tombstones=tombstones, seconds=round(seconds, 2))
        return BuildResult(version, build_type, dense.ntotal, tombstones, len(sparse), seconds)

    def _compatible(self, manifest: dict[str, Any]) -> bool:
        return (
            manifest.get("embedding_model") == self.settings.embedding.model_name
            and manifest.get("dimension") == self.settings.embedding.dimension
        )

    def _write_version_dir(
        self,
        final_dir: Path,
        dense: FaissHNSWIndex,
        sparse: BM25Index,
        metas: list[ChunkMeta],
        manifest: dict[str, Any],
    ) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".building-{final_dir.name}-{uuid.uuid4().hex[:8]}"
        tmp.mkdir()
        try:
            dense.save(tmp / "dense.faiss")
            sparse.save(tmp / "sparse")
            (tmp / "meta.json").write_text(
                json.dumps([asdict(m) for m in metas], ensure_ascii=False), encoding="utf-8"
            )
            files = sorted(p for p in tmp.rglob("*") if p.is_file())
            manifest["files"] = {p.relative_to(tmp).as_posix(): _sha256_file(p) for p in files}
            manifest_path = tmp / "manifest.json"
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
            for p in [*files, manifest_path]:
                with p.open("rb") as fh:
                    os.fsync(fh.fileno())
            if final_dir.exists():  # leftover from a crashed build with the same number
                shutil.rmtree(final_dir)
            os.replace(tmp, final_dir)
            return _sha256_file(final_dir / "manifest.json")
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

    # ------------------------------------------------------------------ load / recovery
    def _load_dir(self, directory: Path, expected_manifest_sha: str | None) -> IndexBundle:
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            raise IndexCorruptedError(f"Missing manifest in {directory}")
        if expected_manifest_sha and _sha256_file(manifest_path) != expected_manifest_sha:
            raise IndexCorruptedError(f"Manifest checksum mismatch in {directory}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for rel, sha in manifest.get("files", {}).items():
            p = directory / rel
            if not p.exists() or _sha256_file(p) != sha:
                raise IndexCorruptedError(f"Checksum mismatch for {rel} in {directory}")
        if not self._compatible(manifest):
            raise IndexCorruptedError(
                f"Index built with {manifest.get('embedding_model')} but config uses "
                f"{self.settings.embedding.model_name}"
            )
        dense = FaissHNSWIndex.load(directory / "dense.faiss", ef_search=self.settings.index.hnsw_ef_search)
        sparse = BM25Index.load(directory / "sparse", self.tokenizer)
        metas = [ChunkMeta(**{**m, **{k: tuple(m[k]) for k in ("crops", "states", "seasons", "pests", "diseases")}})
                 for m in json.loads((directory / "meta.json").read_text(encoding="utf-8"))]
        return IndexBundle(int(manifest["version"]), dense, sparse, ChunkMetadataStore(metas), manifest)

    async def initialize(self) -> None:
        """Startup recovery: load the newest verifiable version, else rebuild from Postgres."""
        async with self.db.session() as s:
            repo = IndexVersionRepository(s)
            active = await repo.get_active()
            ready = list(await repo.ready_versions())
        candidates = ([active] if active else []) + [r for r in ready if not active or r.version != active.version]
        for row in candidates:
            try:
                bundle = await asyncio.to_thread(self._load_dir, Path(row.path), row.manifest_sha256)
            except (IndexCorruptedError, OSError, ValueError) as exc:
                log.error("index_version_unusable", version=row.version, error=str(exc))
                async with self.db.session() as s:
                    await IndexVersionRepository(s).mark(row.version, IndexStatus.FAILED, error=str(exc))
                continue
            if not row.is_active:
                async with self.db.session() as s:
                    await IndexVersionRepository(s).activate(row.version)
                log.warning("index_rolled_back", version=row.version)
            self._swap(bundle)
            break
        await self.reconcile()

    async def reconcile(self) -> BuildResult | None:
        """Bring the index in line with Postgres (missed builds, crashes mid-ingestion)."""
        async with self.db.session() as s:
            counts = await ChunkRepository(s).count_active()
            db_ids = await ChunkRepository(s).active_child_ids() if self._bundle else set()
        embedded = counts.get("embedded", 0)
        if self._bundle is None:
            if embedded:
                log.warning("index_missing_rebuilding", embedded_chunks=embedded)
                return await self._try_build(full=True, reason="recovery")
            log.info("index_empty", detail="no embedded chunks yet")
            return None
        indexed = {m.chunk_id for m in self._bundle.meta.all()}
        # Only embedded chunks belong in the index; pending ones will be added after embedding.
        if len(indexed - db_ids) > 0 or embedded != len(indexed):
            return await self._try_build(full=False, reason="reconcile")
        return None

    async def _try_build(self, *, full: bool, reason: str) -> BuildResult | None:
        try:
            return await self.build(full=full, reason=reason)
        except ConflictError:
            log.info("index_build_skipped", reason="another process is building")
            return None

    async def maybe_reload(self, *, force: bool = False) -> None:
        """Hot-swap to a version activated by another process (cheap, throttled DB check)."""
        now = time.monotonic()
        if not force and now - self._last_reload_check < self.settings.index.reload_check_seconds:
            return
        self._last_reload_check = now
        async with self.db.session() as s:
            active = await IndexVersionRepository(s).get_active()
        if active is None or (self._bundle and self._bundle.version == active.version):
            return
        try:
            bundle = await asyncio.to_thread(self._load_dir, Path(active.path), active.manifest_sha256)
        except (IndexCorruptedError, OSError) as exc:
            log.error("index_hot_reload_failed", version=active.version, error=str(exc))
            return
        self._swap(bundle)

    def _swap(self, bundle: IndexBundle) -> None:
        self._bundle = bundle  # atomic reference swap; in-flight queries keep the old bundle
        INDEX_VERSION.set(bundle.version)
        INDEX_VECTORS.set(bundle.dense.ntotal)
        log.info("index_loaded", version=bundle.version, vectors=bundle.dense.ntotal, chunks=len(bundle.meta))

    async def _retire_old_versions(self) -> None:
        keep = self.settings.index.keep_versions
        async with self.db.session() as s:
            repo = IndexVersionRepository(s)
            ready = list(await repo.ready_versions())
            for row in ready[keep:]:
                if row.is_active:
                    continue
                await repo.mark(row.version, IndexStatus.RETIRED)
                shutil.rmtree(row.path, ignore_errors=True)
