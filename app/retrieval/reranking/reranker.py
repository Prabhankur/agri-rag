"""Composite reranker: model relevance + deterministic agronomic suitability signals.

final = Σ w_i · s_i / Σ w_i  over
  relevance   – cross-encoder (or LLM / RRF fallback) score
  crop        – does the passage apply to the crop asked about?
  geography   – same state > national guidance > a different state
  season      – same season > season-agnostic > different season
  reliability – source prior (CIBRC > ICAR > KVK > other; configurable)
  freshness   – exponential decay by publication age (half-life configurable)

Metadata signals are deterministic and explainable (returned in ``score_breakdown``), which
matters when an agronomist asks "why was this advisory shown?".
"""

from __future__ import annotations

from datetime import date

from app.core.config import RerankerSettings
from app.domain.models import EvidenceChunk, QueryAnalysis
from app.retrieval.reranking.base import FusedScoreFallback, RelevanceScorer


def _set_match(wanted: set[str], have: list[str], *, generic: float, mismatch: float) -> float:
    if not wanted:
        return 0.5  # neutral: question did not specify
    if not have:
        return generic
    return 1.0 if wanted.intersection(have) else mismatch


class CompositeReranker:
    def __init__(self, settings: RerankerSettings, scorer: RelevanceScorer, today: date | None = None):
        self.s = settings
        self.scorer = scorer
        self._today = today

    def _freshness(self, published: date | None) -> float:
        if published is None:
            return 0.5
        today = self._today or date.today()
        age_years = max((today - published).days / 365.25, 0.0)
        return 0.5 ** (age_years / self.s.freshness_half_life_years)

    async def rerank(
        self, analysis: QueryAnalysis, evidence: list[EvidenceChunk], fused_scores: list[float], top_k: int
    ) -> list[EvidenceChunk]:
        if not evidence:
            return []
        if isinstance(self.scorer, FusedScoreFallback):
            self.scorer.set_fused(fused_scores)
        passages = [
            (" > ".join(e.heading_path) + "\n" + e.text) if e.heading_path else e.text for e in evidence
        ]
        relevance = await self.scorer.score(analysis.dense_query, passages)
        weights = {
            "relevance": self.s.weight_relevance,
            "crop": self.s.weight_crop,
            "geography": self.s.weight_geography,
            "season": self.s.weight_season,
            "reliability": self.s.weight_reliability,
            "freshness": self.s.weight_freshness,
        }
        total_w = sum(weights.values()) or 1.0
        ents = analysis.entities
        for ev, rel in zip(evidence, relevance, strict=True):
            components = {
                "relevance": rel,
                "crop": _set_match(ents.crops, ev.crops, generic=0.6, mismatch=0.0),
                "geography": _set_match(ents.locations, ev.states, generic=0.7, mismatch=0.2),
                "season": _set_match(ents.seasons, ev.seasons, generic=0.7, mismatch=0.3),
                "reliability": self.s.source_reliability.get(ev.source_type, self.s.source_reliability.get("other", 0.5)),
                "freshness": self._freshness(ev.publication_date),
            }
            ev.score = sum(weights[k] * v for k, v in components.items()) / total_w
            ev.score_breakdown = {k: round(v, 4) for k, v in components.items()}
            # Crop-specific passage for a *different* crop: never let metadata boosts rescue it.
            if ents.crops and ev.crops and not ents.crops.intersection(ev.crops):
                ev.score *= 0.5
                ev.score_breakdown["crop_mismatch_penalty"] = 0.5
        ranked = sorted(evidence, key=lambda e: e.score, reverse=True)
        return ranked[:top_k]
