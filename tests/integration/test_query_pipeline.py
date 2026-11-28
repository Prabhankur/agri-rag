from __future__ import annotations

import pytest
from sqlalchemy import select

from app.core.exceptions import TransientProviderError
from app.database.models import LLMUsage, QueryLog
from app.domain.enums import AnswerStatus
from app.services.container import build_container
from tests.fakes import (
    HashingEmbedder,
    OverlapScorer,
    ScriptedProvider,
    grounded_answer_from_prompt,
    provider_config,
)
from tests.integration.conftest import ingest_all

pytestmark = pytest.mark.integration

DOSE_CLAIM = "Spray Examplocide 20% SC @ 1.5 ml per litre of water at the tillering stage."


async def test_end_to_end_answer_with_traceable_citations(container, corpus, llm_provider):
    await ingest_all(container)
    llm_provider.default = grounded_answer_from_prompt("1.5 ml per litre", DOSE_CLAIM)
    result = await container.query_service.answer(
        "How to control yellow stem borer in rice?", request_id="req-test-1"
    )
    a = result.answer
    assert a.status == AnswerStatus.ANSWERED, a.markdown
    assert a.citations and a.citations[0].source_uri == "file://raw/icar/rice_advisory.md"
    assert a.citations[0].page_start is None  # markdown has no pages; PDFs carry page numbers
    assert "1.5 ml per litre" in a.markdown
    assert any("CIBRC" in n for n in a.notices)  # pesticide safety notice always added
    assert result.analysis.entities.crops == {"rice"}
    assert set(result.timings_ms) >= {"understanding", "retrieval", "rerank", "generation", "total"}

    async with container.db.session() as s:
        log = await s.scalar(select(QueryLog).where(QueryLog.request_id == "req-test-1"))
        usage = (await s.scalars(select(LLMUsage))).all()
    assert log.answer_status == "answered" and log.query_text is None  # privacy default
    assert log.cited_chunk_ids == a.citations[0].chunk_ids
    assert usage and usage[-1].success


async def test_hallucinated_dose_never_reaches_the_user(container, corpus, llm_provider):
    await ingest_all(container)
    llm_provider.default = grounded_answer_from_prompt(
        "1.5 ml per litre", "Spray Examplocide 20% SC @ 3 ml per litre of water."
    )
    a = (await container.query_service.answer("yellow stem borer control in rice")).answer
    assert a.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert "3 ml" not in a.markdown
    assert "unsupported_number_removed" in a.safety_actions


async def test_provider_failover(settings, db, corpus):
    failing = ScriptedProvider(provider_config("primary", 1, max_retries=1), default=TransientProviderError("503"))
    backup = ScriptedProvider(provider_config("backup", 2),
                              default=grounded_answer_from_prompt("1.5 ml per litre", DOSE_CLAIM))
    c = build_container(settings, embedder=HashingEmbedder(64), relevance_scorer=OverlapScorer(),
                        llm_providers=[failing, backup], db=db)
    await c.startup(recover_index=False)
    await ingest_all(c)
    r = await c.query_service.answer("How to control yellow stem borer in rice?")
    assert r.answer.status == AnswerStatus.ANSWERED and r.providers == ["backup"]
    assert len(failing.requests) == 2  # 1 try + 1 retry


async def test_all_llms_down_returns_sources_only(settings, db, corpus):
    down = ScriptedProvider(provider_config("only", 1, max_retries=0), default=TransientProviderError("down"))
    c = build_container(settings, embedder=HashingEmbedder(64), relevance_scorer=OverlapScorer(),
                        llm_providers=[down], db=db)
    await c.startup(recover_index=False)
    await ingest_all(c)
    a = (await c.query_service.answer("How to control yellow stem borer in rice?")).answer
    assert a.status == AnswerStatus.SOURCES_ONLY and a.citations
    assert "llm_unavailable_sources_only" in a.safety_actions


async def test_low_evidence_abstains_without_calling_the_llm(container, corpus, llm_provider):
    await ingest_all(container)
    llm_provider.default = "should not be called"
    a = (await container.query_service.answer("Best smartphone under ten thousand rupees?")).answer
    assert a.status == AnswerStatus.INSUFFICIENT_EVIDENCE
    assert not llm_provider.requests


async def test_hindi_query_gets_hindi_scaffolding(container, corpus, llm_provider):
    await ingest_all(container)
    llm_provider.default = grounded_answer_from_prompt("1.5 ml per litre", DOSE_CLAIM)
    r = await container.query_service.answer("धान में तना छेदक का नियंत्रण कैसे करें?")
    assert r.analysis.language == "hi" and "rice" in r.analysis.entities.crops
    assert r.answer.language == "hi"
    prompt = llm_provider.requests[-1].messages[0].content
    assert "Hindi" in prompt
