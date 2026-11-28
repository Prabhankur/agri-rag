from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, Request

from app.api.v1.dependencies import get_container, require
from app.core.exceptions import ValidationFailedError
from app.core.logging import request_id_ctx
from app.core.security import Principal
from app.domain.enums import Role
from app.domain.models import MetadataFilter
from app.schemas.common import ErrorResponse
from app.schemas.query import AnalysisOut, AnswerPointOut, CitationOut, QueryRequest, QueryResponse
from app.services.container import Container

router = APIRouter(prefix="/query", tags=["query"])


@router.post(
    "",
    response_model=QueryResponse,
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    summary="Ask an agricultural question",
)
async def submit_query(
    body: QueryRequest,
    request: Request,
    principal: Principal = Depends(require(Role.READER)),
    container: Container = Depends(get_container),
) -> QueryResponse:
    if len(body.query) > container.settings.security.max_query_chars:
        raise ValidationFailedError(
            f"Query exceeds {container.settings.security.max_query_chars} characters"
        )
    filters = None
    if body.filters:
        lex = container.lexicon
        f = body.filters
        filters = MetadataFilter(
            crops={lex.canonicalize("crops", c) or c for c in f.crops},
            states={lex.canonicalize("locations", s) or s for s in f.states},
            seasons=set(f.seasons),
            source_types={s.value for s in f.source_types},
            document_types={d.value for d in f.document_types},
            min_publication_year=f.min_publication_year,
        )
    rid = request_id_ctx.get()
    result = await container.query_service.answer(
        body.query, language=body.language, filters=filters, request_id=rid, api_key_id=principal.key_id
    )
    a = result.answer
    debug = None
    if body.include_debug and principal.has(Role.ADMIN):
        debug = {
            "dense_query": result.analysis.dense_query,
            "sparse_query": result.analysis.sparse_query,
            "evidence": [
                {"chunk_id": e.chunk_id, "score": round(e.score, 4), "breakdown": e.score_breakdown,
                 "title": e.title, "source_type": e.source_type}
                for e in result.evidence
            ],
            "index_version": result.retrieval.index_version if result.retrieval else None,
            "dense_candidates": result.retrieval.dense_count if result.retrieval else 0,
            "sparse_candidates": result.retrieval.sparse_count if result.retrieval else 0,
            "providers": result.providers,
            "tokens": result.total_tokens,
            "cost_usd": round(result.cost_usd, 6),
            "safety_actions": a.safety_actions,
        }
    return QueryResponse(
        request_id=rid,
        status=a.status.value,
        language=a.language,
        answer_markdown=a.markdown,
        summary=a.summary,
        points=[AnswerPointOut(**p) for p in a.points],
        applicability=a.applicability,
        missing_information=a.missing_information,
        follow_up_question=a.follow_up_question,
        notices=a.notices,
        citations=[CitationOut(**asdict(c)) for c in a.citations],
        analysis=AnalysisOut(
            intent=result.analysis.intent.value,
            language=result.analysis.language,
            entities=result.analysis.entities.to_dict(),
            used_llm=result.analysis.used_llm,
            filter_level=result.retrieval.filter_level if result.retrieval else None,
            warnings=result.analysis.warnings,
        ),
        timings_ms={k: round(v, 1) for k, v in result.timings_ms.items()},
        debug=debug,
    )
