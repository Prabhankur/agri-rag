from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from app.core.config import RerankerSettings
from app.domain.enums import Intent
from app.domain.models import ChunkMeta, EntitySet, EvidenceChunk, MetadataFilter, QueryAnalysis
from app.retrieval.dense.faiss_index import FaissHNSWIndex
from app.retrieval.filters import ChunkMetadataStore
from app.retrieval.fusion.rrf import reciprocal_rank_fusion
from app.retrieval.reranking.base import FusedScoreFallback
from app.retrieval.reranking.reranker import CompositeReranker
from app.retrieval.sparse.bm25_index import BM25Index
from app.retrieval.sparse.tokenizer import AgriTokenizer
from tests.fakes import HashingEmbedder, OverlapScorer


# ------------------------------------------------------------------ FAISS
@pytest.fixture
def dense_index() -> tuple[FaissHNSWIndex, HashingEmbedder, list[str]]:
    emb = HashingEmbedder(dim=64)
    texts = [f"rice stem borer spray schedule {i}" if i % 2 else f"wheat yellow rust fungicide {i}" for i in range(200)]
    idx = FaissHNSWIndex.create(64, m=16, ef_construction=64, ef_search=64)
    idx.add(np.arange(1000, 1200, dtype=np.int64), emb.embed_documents(texts))
    return idx, emb, texts


def test_faiss_search_returns_external_ids(dense_index):
    idx, emb, _ = dense_index
    res = idx.search(emb.embed_query("wheat yellow rust"), 5)
    assert len(res) == 5 and all(1000 <= cid < 1200 and cid % 2 == 0 for cid, _ in res)
    assert res == sorted(res, key=lambda r: -r[1])


def test_faiss_filtered_search_selector_and_bruteforce(dense_index):
    idx, emb, _ = dense_index
    allowed = np.array([1001, 1003, 1004], dtype=np.int64)
    res = idx.search(emb.embed_query("wheat yellow rust"), 5, allowed)  # brute-force path
    assert {cid for cid, _ in res} <= set(allowed.tolist())
    idx.brute_force_max = 1  # force HNSW + IDSelectorBatch path
    res2 = idx.search(emb.embed_query("wheat yellow rust"), 5, allowed)
    assert {cid for cid, _ in res2} <= set(allowed.tolist())
    assert idx.search(emb.embed_query("x"), 5, np.array([], dtype=np.int64)) == []


def test_faiss_persistence_and_clone(tmp_path, dense_index):
    idx, emb, _ = dense_index
    idx.save(tmp_path / "d.faiss")
    loaded = FaissHNSWIndex.load(tmp_path / "d.faiss", ef_search=64)
    q = emb.embed_query("rice stem borer")
    assert loaded.search(q, 3) == idx.search(q, 3)
    clone = idx.clone()
    clone.add(np.array([5000], dtype=np.int64), emb.embed_documents(["brand new chunk"]))
    assert clone.ntotal == idx.ntotal + 1


# ------------------------------------------------------------------ BM25
def test_tokenizer_keeps_agri_terms():
    toks = AgriTokenizer().tokenize("Spray lambda-cyhalothrin 5 EC on HD-3086; 2,4-D for weeds; गेहूं में खाद")
    for t in ("lambda-cyhalothrin", "cyhalothrin", "hd3086", "5ec", "2,4-d", "गेहूं", "खाद"):
        assert t in toks
    assert "में" not in toks and "on" not in toks


def test_bm25_search_filter_and_persistence(tmp_path):
    tok = AgriTokenizer()
    idx = BM25Index.build([10, 20, 30], ["rice stem borer spray", "wheat yellow rust propiconazole",
                                         "rice blast tricyclazole spray"], tok)
    assert idx.search("rice blast", 3)[0][0] == 30
    assert [c for c, _ in idx.search("rice", 3, np.array([10]))] == [10]
    assert idx.search("unknownword", 3) == []
    idx.save(tmp_path / "s")
    again = BM25Index.load(tmp_path / "s", tok)
    assert again.search("propiconazole", 1)[0][0] == 20
    empty = BM25Index.build([], [], tok)
    assert empty.search("x", 3) == []


# ------------------------------------------------------------------ RRF
def test_rrf_math_weights_and_dedup():
    fused = reciprocal_rank_fusion(
        {"dense": [(1, 0.9), (2, 0.8), (2, 0.7)], "sparse": [(2, 12.0), (3, 5.0)]}, k=60
    )
    scores = {c.chunk_id: c.fused_score for c in fused}
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[1] == pytest.approx(1 / 61)
    assert fused[0].chunk_id == 2
    assert fused[0].dense_rank == 2 and fused[0].sparse_rank == 1
    only_sparse = reciprocal_rank_fusion({"dense": [(1, 1.0)], "sparse": [(3, 1.0)]}, weights={"dense": 0.0})
    assert [c.chunk_id for c in only_sparse] == [3]


# ------------------------------------------------------------------ filters
def _meta(cid: int, crops=(), states=(), seasons=(), source="icar", year=None) -> ChunkMeta:
    return ChunkMeta(chunk_id=cid, document_id=cid, parent_id=None, source_type=source,
                     document_type="general", crops=crops, states=states, seasons=seasons, publication_year=year)


def test_metadata_filter_strict_vs_soft():
    store = ChunkMetadataStore([
        _meta(1, crops=("rice",), states=("punjab",)),
        _meta(2, crops=("rice",)),                       # national rice guidance
        _meta(3, crops=("wheat",), states=("punjab",)),
        _meta(4, source="cibrc", year=2015),
    ])
    f = MetadataFilter(crops={"rice"}, states={"punjab"})
    assert set(store.allowed_ids(f, mode="strict").tolist()) == {1}
    assert set(store.allowed_ids(f, mode="soft").tolist()) == {1, 2, 4}
    assert set(store.allowed_ids(MetadataFilter(source_types={"cibrc"}), mode="soft").tolist()) == {4}
    assert set(store.allowed_ids(MetadataFilter(min_publication_year=2020), mode="soft").tolist()) == {1, 2, 3}


# ------------------------------------------------------------------ reranking
def _ev(cid: int, text: str, crops=(), states=(), source="icar", published=None) -> EvidenceChunk:
    return EvidenceChunk(
        chunk_id=cid, document_id=cid, text=text, parent_text=None, heading_path=[], page_start=1,
        page_end=1, source_type=source, document_type="general", title="t", source_uri=f"u{cid}",
        publisher=None, publication_date=published, states=list(states), seasons=[], crops=list(crops),
        score=0.0,
    )


def _analysis(crops=(), locations=()) -> QueryAnalysis:
    ents = EntitySet(crops=set(crops), locations=set(locations))
    return QueryAnalysis("q", "en", Intent.PEST_MANAGEMENT, ents, "rice stem borer control", "rice stem borer",
                         MetadataFilter())


async def test_composite_reranker_prefers_matching_crop_region_and_source():
    rr = CompositeReranker(RerankerSettings(), OverlapScorer(), today=date(2026, 1, 1))
    ev = [
        _ev(1, "rice stem borer control spray", crops=("wheat",)),
        _ev(2, "rice stem borer control spray", crops=("rice",), states=("punjab",), source="kvk"),
        _ev(3, "rice stem borer control spray", crops=("rice",), source="cibrc", published=date(2025, 1, 1)),
    ]
    out = await rr.rerank(_analysis(crops={"rice"}, locations={"punjab"}), ev, [0.1, 0.1, 0.1], top_k=3)
    assert out[-1].chunk_id == 1 and "crop_mismatch_penalty" in out[-1].score_breakdown
    assert {out[0].chunk_id, out[1].chunk_id} == {2, 3}
    assert set(out[0].score_breakdown) >= {"relevance", "crop", "geography", "season", "reliability", "freshness"}


async def test_fused_score_fallback_normalises():
    fb = FusedScoreFallback()
    fb.set_fused([0.03, 0.02, 0.01])
    assert await fb.score("q", ["a", "b", "c"]) == pytest.approx([1.0, 0.5, 0.0])
