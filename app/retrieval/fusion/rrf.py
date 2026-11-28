"""Weighted Reciprocal Rank Fusion.

score(d) = Σ_r  w_r / (k + rank_r(d))      (rank starts at 1; absent → no contribution)

RRF uses ranks, not raw scores, so it needs no calibration between cosine similarities and
BM25 scores, whose scales are incomparable. ``k`` (default 60, Cormack et al. 2009) damps the
dominance of top ranks; weights let operators favour one retriever per deployment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from app.domain.models import Candidate


def reciprocal_rank_fusion(
    ranked_lists: Mapping[str, Sequence[tuple[int, float]]],
    *,
    k: int = 60,
    weights: Mapping[str, float] | None = None,
    limit: int | None = None,
) -> list[Candidate]:
    weights = weights or {}
    by_id: dict[int, Candidate] = {}
    for name, results in ranked_lists.items():
        w = weights.get(name, 1.0)
        if w <= 0:
            continue
        seen: set[int] = set()
        rank = 0
        for chunk_id, score in results:
            if chunk_id in seen:  # duplicate within one list: keep best rank only
                continue
            seen.add(chunk_id)
            rank += 1
            cand = by_id.setdefault(chunk_id, Candidate(chunk_id=chunk_id))
            cand.fused_score += w / (k + rank)
            if name == "dense":
                cand.dense_rank, cand.dense_score = rank, score
            elif name == "sparse":
                cand.sparse_rank, cand.sparse_score = rank, score
    fused = sorted(
        by_id.values(),
        key=lambda c: (-c.fused_score, min(c.dense_rank or 10**9, c.sparse_rank or 10**9), c.chunk_id),
    )
    return fused[:limit] if limit else fused
