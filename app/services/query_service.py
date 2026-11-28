"""Orchestrates the three-stage pipeline for one user query.

Stage 1  QueryUnderstanding     → QueryAnalysis (entities, filters, reformulated queries)
Stage 2  HybridRetriever        → RRF candidates → top-N hydrate → CompositeReranker → top-K
Stage 3  AnswerGenerator        → grounded JSON answer → safety validation → rendered markdown

Deterministic gates around the LLM calls:
* out-of-scope / clarification needed → no retrieval, no generation
* retrieval empty or best relevance < ``min_evidence_score`` → abstain without calling the LLM
* all LLMs unavailable or budget exhausted → return verified sources only (no synthesis)
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

from app.core.config import Settings
from app.core.exceptions import AllProvidersFailedError, BudgetExceededError
from app.core.logging import get_logger
from app.core.observability import ABSTENTIONS, QUERIES, RERANK_TOP_SCORE, STAGE_LATENCY
from app.database.repositories import QueryLogRepository
from app.database.session import Database
from app.domain.enums import AnswerStatus, Intent
from app.domain.models import EvidenceChunk, MetadataFilter, QueryAnalysis
from app.generation.answer_generator import AnswerGenerator, Citation, GeneratedAnswer
from app.generation.prompts.templates import PROMPT_VERSION
from app.generation.query_understanding import QueryUnderstanding
from app.retrieval.index_manager import IndexManager
from app.retrieval.pipeline import HybridRetriever, RetrievalResult
from app.retrieval.reranking.reranker import CompositeReranker
from app.services.evidence import EvidenceLoader

log = get_logger(__name__)


@dataclass(slots=True)
class QueryResult:
    answer: GeneratedAnswer
    analysis: QueryAnalysis
    evidence: list[EvidenceChunk] = field(default_factory=list)
    retrieval: RetrievalResult | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    total_tokens: int = 0
    cost_usd: float = 0.0
    providers: list[str] = field(default_factory=list)


class QueryService:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        understanding: QueryUnderstanding,
        retriever: HybridRetriever,
        evidence_loader: EvidenceLoader,
        reranker: CompositeReranker,
        generator: AnswerGenerator,
        index_manager: IndexManager,
    ) -> None:
        self.settings = settings
        self.db = db
        self.understanding = understanding
        self.retriever = retriever
        self.loader = evidence_loader
        self.reranker = reranker
        self.generator = generator
        self.index_manager = index_manager

    async def answer(
        self,
        query: str,
        *,
        language: str | None = None,
        filters: MetadataFilter | None = None,
        request_id: str | None = None,
        api_key_id: int | None = None,
    ) -> QueryResult:
        timings: dict[str, float] = {}
        t_total = time.perf_counter()
        error_code: str | None = None
        result: QueryResult | None = None
        try:
            await self.index_manager.maybe_reload()

            t = time.perf_counter()
            analysis = await self.understanding.analyze(
                query, language=language, request_id=request_id, explicit_filters=filters
            )
            timings["understanding"] = _ms(t)

            if analysis.intent == Intent.OUT_OF_SCOPE:
                ABSTENTIONS.labels("out_of_scope").inc()
                result = QueryResult(self.generator.out_of_scope(analysis), analysis)
                return result
            if analysis.needs_clarification and analysis.intent in (
                Intent.PEST_MANAGEMENT, Intent.DISEASE_MANAGEMENT
            ) and not analysis.entities.crops:
                ABSTENTIONS.labels("clarification").inc()
                result = QueryResult(self.generator.clarification(analysis), analysis)
                return result

            t = time.perf_counter()
            retrieval = await self.retriever.retrieve(analysis)
            timings["retrieval"] = _ms(t)
            pool = retrieval.candidates[: self.settings.retrieval.rerank_top_n]

            t = time.perf_counter()
            evidence = await self.loader.load(pool)
            fused = [e.fused_score for e in evidence]
            reranked = await self.reranker.rerank(
                analysis, evidence, fused, self.settings.retrieval.final_top_k
            )
            timings["rerank"] = _ms(t)

            best_rel = max((e.score_breakdown.get("relevance", 0.0) for e in reranked), default=0.0)
            if reranked:
                RERANK_TOP_SCORE.observe(reranked[0].score)
            if not reranked or best_rel < self.settings.generation.min_evidence_score:
                ABSTENTIONS.labels("low_evidence" if reranked else "no_retrieval").inc()
                result = QueryResult(
                    self.generator.insufficient(analysis, actions=["abstained_low_evidence"]),
                    analysis, reranked, retrieval,
                )
                return result

            t = time.perf_counter()
            try:
                answer = await self.generator.generate(
                    analysis, reranked, filter_level=retrieval.filter_level, request_id=request_id
                )
            except (AllProvidersFailedError, BudgetExceededError) as exc:
                ABSTENTIONS.labels("llm_unavailable").inc()
                error_code = exc.code
                answer = self._sources_only(analysis, reranked)
            timings["generation"] = _ms(t)
            if answer.status == AnswerStatus.INSUFFICIENT_EVIDENCE:
                ABSTENTIONS.labels("generator_insufficient").inc()
            result = QueryResult(
                answer, analysis, reranked, retrieval,
                total_tokens=sum(r.input_tokens + r.output_tokens for r in answer.llm_responses),
                cost_usd=sum(r.cost_usd for r in answer.llm_responses),
                providers=[r.provider for r in answer.llm_responses],
            )
            return result
        except Exception as exc:
            error_code = getattr(exc, "code", type(exc).__name__)
            raise
        finally:
            timings["total"] = _ms(t_total)
            for stage, ms in timings.items():
                STAGE_LATENCY.labels(stage).observe(ms / 1000)
            if result is not None:
                result.timings_ms = timings
                QUERIES.labels(result.answer.status.value, result.analysis.language).inc()
            await self._log(query, result, timings, request_id, api_key_id, error_code)

    def _sources_only(self, analysis: QueryAnalysis, evidence: list[EvidenceChunk]) -> GeneratedAnswer:
        """Graceful degradation: show verified excerpts, never an unverified synthesis."""
        ans = self.generator.insufficient(analysis, actions=["llm_unavailable_sources_only"])
        ans.status = AnswerStatus.SOURCES_ONLY
        ans.citations = [
            Citation(
                id=f"S{i}", title=e.title, source_type=e.source_type, publisher=e.publisher,
                publication_date=e.publication_date, source_uri=e.source_uri, document_id=e.document_id,
                chunk_ids=[e.chunk_id], page_start=e.page_start, page_end=e.page_end,
                section=" > ".join(e.heading_path), excerpt=e.text[:600],
            )
            for i, e in enumerate(evidence, 1)
        ]
        ans.markdown = "\n\n".join(
            [ans.markdown] + [f"[{c.id}] {c.title or ''} ({c.source_type.upper()}): {c.excerpt}" for c in ans.citations]
        )
        return ans

    async def _log(
        self,
        query: str,
        result: QueryResult | None,
        timings: dict[str, float],
        request_id: str | None,
        api_key_id: int | None,
        error_code: str | None,
    ) -> None:
        try:
            async with self.db.session() as s:
                await QueryLogRepository(s).add(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    query_text=query if self.settings.observability.store_query_text else None,
                    query_sha256=hashlib.sha256(query.encode("utf-8")).hexdigest(),
                    language=result.analysis.language if result else None,
                    intent=result.analysis.intent.value if result else None,
                    entities=result.analysis.entities.to_dict() if result else {},
                    answer_status=result.answer.status.value if result else None,
                    retrieved=[
                        {"chunk_id": e.chunk_id, "score": round(e.score, 4), **e.score_breakdown}
                        for e in (result.evidence if result else [])
                    ],
                    cited_chunk_ids=[cid for c in (result.answer.citations if result else []) for cid in c.chunk_ids],
                    top_score=result.evidence[0].score if result and result.evidence else None,
                    safety_actions=result.answer.safety_actions if result else [],
                    stage_latency_ms={**{k: round(v, 1) for k, v in timings.items()},
                                      "prompt_version": PROMPT_VERSION,
                                      "filter_level": result.retrieval.filter_level if result and result.retrieval else None},
                    providers_used=result.providers if result else [],
                    total_tokens=result.total_tokens if result else 0,
                    cost_usd=result.cost_usd if result else 0,
                    index_version=result.retrieval.index_version if result and result.retrieval else None,
                    error_code=error_code,
                )
        except Exception:  # logging must never break the response
            log.exception("query_log_failed")


def _ms(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000
