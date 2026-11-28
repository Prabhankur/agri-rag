from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence


class RelevanceScorer(ABC):
    """Scores (query, passage) relevance in [0, 1]."""

    name: str = "base"

    @abstractmethod
    async def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class FusedScoreFallback(RelevanceScorer):
    """No model: min-max normalised RRF scores. Used when RERANKER__PROVIDER=none."""

    name = "rrf"

    def __init__(self) -> None:
        self._scores: list[float] = []

    def set_fused(self, scores: Sequence[float]) -> None:
        self._scores = list(scores)

    async def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not self._scores:
            return [0.5] * len(passages)
        lo, hi = min(self._scores), max(self._scores)
        if hi == lo:
            return [1.0] * len(passages)
        return [(s - lo) / (hi - lo) for s in self._scores]
