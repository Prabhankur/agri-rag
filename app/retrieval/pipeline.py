"""Hybrid retrieval: dense (FAISS/HNSW) + sparse (BM25) → weighted RRF → diversity limits.

Filter relaxation ladder: strict filters → soft filters → no filters. Each step is recorded so
the generator can tell the user when, e.g., no Punjab-specific guidance was found and national
guidance is being shown instead.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from app.core.config import RetrievalSettings
from app.core.observability import FILTER_RELAXATIONS, RETRIEVAL_EMPTY, RETRIEVAL_RESULTS
from app.domain.models import Candidate, MetadataFilter, QueryAnalysis
from app.embeddings.base import EmbeddingProvider
from app.retrieval.fusion.rrf import reciprocal_rank_fusion
from app.retrieval.index_manager import IndexBundle, IndexManager


@dataclass(slots=True)
class RetrievalResult:
    candidates: list[Candidate]
    filter_level: str
    index_version: int
    dense_count: int
    sparse_count: int
    timings_ms: dict[str, float] = field(default_factory=dict)


class HybridRetriever:
    MIN_RESULTS_BEFORE_RELAXING = 3

    def __init__(
        self, index_manager: IndexManager, embedder: EmbeddingProvider, settings: RetrievalSettings
    ) -> None:
        self.index_manager = index_manager
        self.embedder = embedder
        self.s = settings

    async def retrieve(self, analysis: QueryAnalysis) -> RetrievalResult:
        bundle = self.index_manager.require()
        timings: dict[str, float] = {}

        t = time.perf_counter()
        query_vec = await asyncio.to_thread(self.embedder.embed_query, analysis.dense_query)
        timings["embed_query"] = (time.perf_counter() - t) * 1000

        levels: list[tuple[str, MetadataFilter | None, str]] = []
        if not analysis.filters.is_empty():
            levels.append(("strict", analysis.filters, "strict"))
            levels.append(("soft", analysis.filters, "soft"))
        levels.append(("none", None, "soft"))

        dense: list[tuple[int, float]] = []
        sparse: list[tuple[int, float]] = []
        level_used = "none"
        t = time.perf_counter()
        for level, flt, mode in levels:
            allowed = bundle.meta.allowed_ids(flt, mode=mode) if flt is not None else None
            dense, sparse = await asyncio.to_thread(
                self._search, bundle, query_vec, analysis.sparse_query, allowed
            )
            level_used = level
            if len({c for c, _ in dense} | {c for c, _ in sparse}) >= self.MIN_RESULTS_BEFORE_RELAXING:
                break
        timings["search"] = (time.perf_counter() - t) * 1000
        FILTER_RELAXATIONS.labels(level_used).inc()
        RETRIEVAL_RESULTS.labels("dense").observe(len(dense))
        RETRIEVAL_RESULTS.labels("sparse").observe(len(sparse))

        fused = reciprocal_rank_fusion(
            {"dense": dense, "sparse": sparse},
            k=self.s.rrf_k,
            weights={"dense": self.s.dense_weight, "sparse": self.s.sparse_weight},
        )
        candidates = self._diversify(fused, bundle)[: self.s.candidate_pool]
        if not candidates:
            RETRIEVAL_EMPTY.inc()
        return RetrievalResult(
            candidates=candidates,
            filter_level=level_used,
            index_version=bundle.version,
            dense_count=len(dense),
            sparse_count=len(sparse),
            timings_ms=timings,
        )

    def _search(
        self,
        bundle: IndexBundle,
        query_vec: np.ndarray,
        sparse_query: str,
        allowed: np.ndarray | None,
    ) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        # Over-fetch from the dense index when unfiltered: tombstoned vectors may occupy slots.
        tombstones = int(bundle.manifest.get("tombstone_count", 0))
        k_dense = self.s.dense_top_k + (min(tombstones, self.s.dense_top_k) if allowed is None else 0)
        dense = [
            (cid, s) for cid, s in bundle.dense.search(query_vec, k_dense, allowed) if cid in bundle.meta
        ][: self.s.dense_top_k]
        sparse = bundle.sparse.search(sparse_query, self.s.sparse_top_k, allowed)
        return dense, sparse

    def _diversify(self, fused: list[Candidate], bundle: IndexBundle) -> list[Candidate]:
        """Cap chunks per parent section so one long section cannot fill the whole pool."""
        per_parent: Counter[int] = Counter()
        out: list[Candidate] = []
        for cand in fused:
            meta = bundle.meta.get(cand.chunk_id)
            if meta is None:
                continue
            key = meta.parent_id if meta.parent_id is not None else -cand.chunk_id
            if per_parent[key] >= self.s.max_chunks_per_parent:
                continue
            per_parent[key] += 1
            out.append(cand)
        return out
