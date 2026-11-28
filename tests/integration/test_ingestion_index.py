from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from sqlalchemy import func, select

from app.database.models import Chunk, ChunkEmbedding, Document, IndexVersion, IngestionEvent
from app.domain.enums import IndexStatus
from app.domain.models import MetadataFilter
from app.retrieval.index_manager import IndexManager
from app.retrieval.sparse.tokenizer import AgriTokenizer
from tests.integration.conftest import ingest, ingest_all

pytestmark = pytest.mark.integration


async def _scalar(container, stmt):
    async with container.db.session() as s:
        return await s.scalar(stmt)


async def test_ingestion_persists_documents_chunks_metadata_and_provenance(container, corpus):
    await ingest_all(container)
    async with container.db.session() as s:
        docs = (await s.scalars(select(Document).order_by(Document.id))).unique().all()
        assert len(docs) == 4
        by_name = {d.filename: d for d in docs}
        cibrc = by_name["registrations.csv"]
        assert cibrc.document_type == "pesticide_registration"
        assert cibrc.extra_metadata["regulatory"] is True
        kvk = by_name["wheat_punjab.html"]
        assert kvk.states == ["punjab"] and kvk.seasons == ["rabi"] and str(kvk.publication_date) == "2024-11-01"
        assert Path(kvk.stored_path).exists()  # immutable original kept for citation provenance
        rice = by_name["rice_advisory.md"]
        assert "rice" in rice.crops and rice.source_uri == "file://raw/icar/rice_advisory.md"

        children = (await s.scalars(select(Chunk).where(Chunk.kind == "child"))).unique().all()
        assert children and all(c.embedding_status == "embedded" for c in children)
        assert all(c.parent_id is not None for c in children)
        kvk_children = [c for c in children if c.document_id == kvk.id]
        assert all(c.states == ["punjab"] for c in kvk_children)  # document geography inherited
        n_vec = await s.scalar(select(func.count()).select_from(ChunkEmbedding))
        assert n_vec == len(children)

    bundle = container.index_manager.require()
    assert bundle.dense.ntotal == len(children) and len(bundle.sparse) == len(children)


async def test_reingestion_is_idempotent_and_updates_create_versions(container, corpus):
    container.settings.index.rebuild_tombstone_ratio = 0.9  # tiny corpus: keep the incremental path
    await ingest_all(container)
    v_before = container.index_manager.require().version
    again = await ingest(container, "icar", "raw/icar")
    assert again["stats"]["outcomes"] == {"unchanged": 2}
    assert container.index_manager.require().version == v_before  # nothing to rebuild

    md = corpus["icar_md"]
    md.write_text(md.read_text().replace("15 days", "14 days"), encoding="utf-8")
    upd = await ingest(container, "icar", "raw/icar/rice_advisory.md")
    assert upd["stats"]["outcomes"] == {"new_version": 1}
    assert upd["stats"]["chunks_deactivated"] > 0
    assert upd["stats"]["index"]["build_type"] == "incremental"

    async with container.db.session() as s:
        versions = (await s.scalars(
            select(Document).where(Document.source_uri == "file://raw/icar/rice_advisory.md").order_by(Document.version)
        )).unique().all()
        assert [d.version for d in versions] == [1, 2]
        assert not versions[0].is_current and versions[0].superseded_by_id == versions[1].id
        old_ids = set((await s.scalars(select(Chunk.id).where(Chunk.document_id == versions[0].id))).all())
        active_old = await s.scalar(select(func.count()).where(Chunk.document_id == versions[0].id, Chunk.is_active))
        assert active_old == 0

    bundle = container.index_manager.require()
    assert bundle.manifest["tombstone_count"] > 0
    assert not (old_ids & {m.chunk_id for m in bundle.meta.all()})  # tombstoned ids not searchable
    analysis = await container.query_service.understanding.analyze("rice stem borer spray repeat days")
    result = await container.query_service.retriever.retrieve(analysis)
    assert result.candidates and not ({c.chunk_id for c in result.candidates} & old_ids)


async def test_duplicates_and_quality_failures_are_reported(container, corpus, settings):
    await ingest_all(container)
    dup = settings.paths.data_dir / "raw" / "dup" / "copy_of_rice.md"
    dup.parent.mkdir(parents=True)
    shutil.copy(corpus["icar_md"], dup)
    (dup.parent / "tiny.txt").write_text("too short", encoding="utf-8")
    (dup.parent / "fake.pdf").write_bytes(b"MZ not really a pdf")
    res = await ingest(container, "icar", "raw/dup")
    assert res["stats"]["outcomes"] == {"duplicate": 1, "failed": 2}
    assert res["status"] == "partially_failed"
    async with container.db.session() as s:
        msgs = (await s.scalars(select(IngestionEvent.message).where(IngestionEvent.outcome == "failed"))).all()
    assert any("quality" in (m or "") for m in msgs)
    assert any("unsupported_document" in (m or "") for m in msgs)


async def test_path_traversal_is_rejected(container, corpus):
    res = await ingest(container, "icar", "../../etc")
    assert res["status"] == "failed" and "UnsafeSourceError" in res["error"]


async def test_metadata_filters_on_real_index(container, corpus):
    await ingest_all(container)
    bundle = container.index_manager.require()
    punjab = bundle.meta.allowed_ids(MetadataFilter(states={"punjab"}), mode="strict")
    async with container.db.session() as s:
        states = (await s.scalars(select(Chunk.states).where(Chunk.id.in_(punjab.tolist())))).all()
    assert punjab.size > 0 and all(st == ["punjab"] for st in states)
    cibrc_ids = bundle.meta.allowed_ids(MetadataFilter(source_types={"cibrc"}), mode="strict")
    assert cibrc_ids.size >= 1


async def test_recovery_from_corrupted_index_falls_back_to_previous_version(container, corpus, settings):
    await ingest(container, "icar", "raw/icar")
    first = container.index_manager.require().version
    await ingest(container, "cibrc", "raw/cibrc")
    second = container.index_manager.require().version
    assert second > first

    async with container.db.session() as s:
        active = await s.scalar(select(IndexVersion).where(IndexVersion.is_active))
    (Path(active.path) / "dense.faiss").write_bytes(b"corrupted")

    fresh = IndexManager(container.db, settings, AgriTokenizer())  # simulates a process restart
    await fresh.initialize()
    bundle = fresh.require()
    async with container.db.session() as s:
        broken = await s.scalar(select(IndexVersion).where(IndexVersion.version == second))
        assert broken.status == IndexStatus.FAILED.value
    # Rolled back to `first`, then reconciled with Postgres → a new version containing everything.
    assert bundle.version > second
    async with container.db.session() as s:
        n = await s.scalar(select(func.count()).where(Chunk.kind == "child", Chunk.is_active))
    assert len(bundle.meta) == n


async def test_full_rebuild_when_index_directory_is_lost(container, corpus, settings):
    await ingest_all(container)
    n = len(container.index_manager.require().meta)
    shutil.rmtree(settings.paths.index_dir)
    fresh = IndexManager(container.db, settings, AgriTokenizer())
    await fresh.initialize()
    rebuilt = fresh.require()
    assert len(rebuilt.meta) == n and rebuilt.manifest["build_type"] == "full"


async def test_embedding_failures_are_reported_and_retried(container, corpus):
    class Broken:
        model_name, dimension = "test-hashing-embedder", 64

        def embed_documents(self, texts):
            raise RuntimeError("model unavailable")

    working = container.embedding_service.provider
    container.embedding_service.provider = Broken()
    res = await ingest(container, "icar", "raw/icar")
    assert res["status"] == "partially_failed" and "failed to embed" in res["error"]
    assert container.index_manager.bundle is None

    container.embedding_service.provider = working
    stats = await container.embedding_service.embed_pending()
    assert stats == {"embedded": res["stats"]["embedding"]["failed"], "failed": 0}
