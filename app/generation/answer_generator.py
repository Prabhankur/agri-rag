"""Stage 3 — grounded answer generation, verification and rendering."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date

from app.core.config import GenerationSettings
from app.core.exceptions import LLMOutputParseError
from app.core.logging import get_logger
from app.core.observability import CITATION_ERRORS, SAFETY_ACTIONS
from app.domain.enums import AnswerStatus, Intent
from app.domain.models import EvidenceChunk, QueryAnalysis
from app.generation.context import BuiltContext, ContextBuilder, SourceRef
from app.generation.language import t
from app.generation.prompts.templates import ANSWER_SCHEMA, ANSWER_SYSTEM, LANGUAGE_NAMES
from app.generation.safety import AnswerSafetyValidator, ValidatedAnswer
from app.llm.base import LLMMessage, LLMRequest, LLMResponse
from app.llm.router import LLMRouter

log = get_logger(__name__)

_CHEMICAL_INTENTS = {Intent.PEST_MANAGEMENT, Intent.DISEASE_MANAGEMENT, Intent.PESTICIDE_REGULATION}


@dataclass(slots=True)
class Citation:
    id: str
    title: str | None
    source_type: str
    publisher: str | None
    publication_date: date | None
    source_uri: str
    document_id: int
    chunk_ids: list[int]
    page_start: int | None
    page_end: int | None
    section: str
    excerpt: str


@dataclass(slots=True)
class GeneratedAnswer:
    status: AnswerStatus
    language: str
    markdown: str
    summary: str
    points: list[dict]
    applicability: dict[str, list[str]]
    missing_information: list[str]
    follow_up_question: str | None
    notices: list[str]
    citations: list[Citation]
    safety_actions: list[str] = field(default_factory=list)
    llm_responses: list[LLMResponse] = field(default_factory=list)


class AnswerGenerator:
    def __init__(
        self,
        router: LLMRouter,
        context_builder: ContextBuilder,
        validator: AnswerSafetyValidator,
        settings: GenerationSettings,
    ) -> None:
        self.router = router
        self.context_builder = context_builder
        self.validator = validator
        self.settings = settings

    async def generate(
        self,
        analysis: QueryAnalysis,
        evidence: list[EvidenceChunk],
        *,
        filter_level: str,
        request_id: str | None = None,
    ) -> GeneratedAnswer:
        lang = analysis.language
        ctx = self.context_builder.build(evidence)
        actions = ["injection_suspect_excluded"] * len(ctx.excluded_chunk_ids)
        if not ctx.sources:
            return self.insufficient(analysis, actions=actions)

        user = self._user_message(analysis, ctx, filter_level)
        system = ANSWER_SYSTEM % LANGUAGE_NAMES.get(lang, "English")
        responses: list[LLMResponse] = []
        raw: dict | None = None
        for attempt in range(2):
            req = LLMRequest(
                messages=[LLMMessage("system", system), LLMMessage("user", user)],
                task="answer_generation",
                temperature=self.settings.temperature if attempt == 0 else 0.0,
                max_output_tokens=self.settings.max_output_tokens,
                json_mode=True,
                json_schema=ANSWER_SCHEMA,
                request_id=request_id,
            )
            resp = await self.router.generate(req)
            responses.append(resp)
            try:
                raw = _parse_json(resp.text)
                break
            except LLMOutputParseError:
                log.warning("answer_json_invalid", attempt=attempt, provider=resp.provider)
        if raw is None:
            ans = self.insufficient(analysis, actions=[*actions, "unparseable_llm_output"])
            ans.llm_responses = responses
            return ans

        validated = self.validator.validate(raw, ctx.by_id())
        actions.extend(validated.safety_actions)
        for a in actions:
            SAFETY_ACTIONS.labels(a).inc()
        if "invalid_citation_dropped" in actions:
            CITATION_ERRORS.inc()

        if validated.status == AnswerStatus.INSUFFICIENT_EVIDENCE or (
            not validated.points and not validated.summary
        ):
            ans = self.insufficient(analysis, actions=actions, missing=validated.missing_information,
                                    follow_up=validated.follow_up_question)
            ans.llm_responses = responses
            return ans

        notices = self._notices(analysis, validated, filter_level, actions)
        citations = self._citations(validated, ctx)
        if not validated.summary:
            validated.summary = t(lang, "summary_withheld")
        return GeneratedAnswer(
            status=validated.status,
            language=lang,
            markdown=self._render(lang, validated, notices, citations),
            summary=validated.summary,
            points=[{"text": p.text, "citations": p.citations, "type": p.type} for p in validated.points],
            applicability=validated.applicability,
            missing_information=validated.missing_information,
            follow_up_question=validated.follow_up_question,
            notices=notices,
            citations=citations,
            safety_actions=actions,
            llm_responses=responses,
        )

    # ------------------------------------------------------------------ non-LLM outcomes
    def insufficient(
        self,
        analysis: QueryAnalysis,
        *,
        actions: list[str] | None = None,
        missing: list[str] | None = None,
        follow_up: str | None = None,
    ) -> GeneratedAnswer:
        lang = analysis.language
        msg = t(lang, "insufficient")
        follow = follow_up or (t(lang, "clarify_default") if analysis.entities.is_empty() else None)
        md = f"**{t(lang, 'answer')}:** {msg}"
        if follow:
            md += f"\n\n{follow}"
        return GeneratedAnswer(
            status=AnswerStatus.INSUFFICIENT_EVIDENCE, language=lang, markdown=md, summary=msg,
            points=[], applicability={}, missing_information=missing or [], follow_up_question=follow,
            notices=[], citations=[], safety_actions=actions or [],
        )

    def clarification(self, analysis: QueryAnalysis) -> GeneratedAnswer:
        lang = analysis.language
        q = analysis.clarification_question or t(lang, "clarify_default")
        return GeneratedAnswer(
            status=AnswerStatus.NEEDS_CLARIFICATION, language=lang, markdown=q, summary=q, points=[],
            applicability={}, missing_information=[], follow_up_question=q, notices=[], citations=[],
        )

    def out_of_scope(self, analysis: QueryAnalysis) -> GeneratedAnswer:
        lang = analysis.language
        msg = t(lang, "out_of_scope")
        return GeneratedAnswer(
            status=AnswerStatus.OUT_OF_SCOPE, language=lang, markdown=msg, summary=msg, points=[],
            applicability={}, missing_information=[], follow_up_question=None, notices=[], citations=[],
        )

    # ------------------------------------------------------------------ helpers
    def _user_message(self, a: QueryAnalysis, ctx: BuiltContext, filter_level: str) -> str:
        lines = [f"Farmer's question: {a.original_query}"]
        known = {k: v for k, v in a.entities.to_dict().items() if v}
        if known:
            lines.append(f"Recognised entities: {json.dumps(known, ensure_ascii=False)}")
        if a.entities.locations and filter_level != "strict":
            lines.append(
                "Note: no sources specific to the farmer's location were retrieved. Say that the "
                "guidance is general or from another region."
            )
        lines.append(f"Respond in: {LANGUAGE_NAMES.get(a.language, 'English')}")
        lines.append(ctx.prompt_block)
        return "\n".join(lines)

    def _notices(self, a: QueryAnalysis, v: ValidatedAnswer, filter_level: str, actions: list[str]) -> list[str]:
        lang = a.language
        notices: list[str] = []
        if a.intent in _CHEMICAL_INTENTS or v.mentions_chemicals:
            notices.append(t(lang, "pesticide_notice"))
        if v.chemical_without_cibrc:
            notices.append(t(lang, "non_cibrc_notice"))
        if a.entities.locations and filter_level != "strict":
            notices.append(t(lang, "regional_notice"))
        if any(x.endswith("_removed") for x in actions):
            notices.append(t(lang, "removed_claims"))
        return notices

    @staticmethod
    def _citations(v: ValidatedAnswer, ctx: BuiltContext) -> list[Citation]:
        by_id = ctx.by_id()
        out: list[Citation] = []
        for sid in v.cited_ids:
            s: SourceRef | None = by_id.get(sid)
            if s is None:
                continue
            h = s.head
            p0, p1 = s.pages
            out.append(
                Citation(
                    id=sid, title=h.title, source_type=h.source_type, publisher=h.publisher,
                    publication_date=h.publication_date, source_uri=h.source_uri,
                    document_id=h.document_id, chunk_ids=[c.chunk_id for c in s.chunks],
                    page_start=p0, page_end=p1, section=" > ".join(h.heading_path),
                    excerpt=s.chunks[0].text[:400],
                )
            )
        return out

    @staticmethod
    def _render(lang: str, v: ValidatedAnswer, notices: list[str], citations: list[Citation]) -> str:
        def cite(ids: list[str]) -> str:
            return " " + " ".join(f"[{c}]" for c in ids) if ids else ""

        md = [f"**{t(lang, 'answer')}:** {v.summary}"]
        recs = [p for p in v.points if p.type == "recommendation"]
        info = [p for p in v.points if p.type == "information"]
        prec = [p for p in v.points if p.type == "precaution"]
        if recs:
            md.append(f"\n**{t(lang, 'what_to_do')}:**")
            md += [f"{i}. {p.text}{cite(p.citations)}" for i, p in enumerate(recs, 1)]
        if info:
            md.append(f"\n**{t(lang, 'information')}:**")
            md += [f"- {p.text}{cite(p.citations)}" for p in info]
        if prec or notices:
            md.append(f"\n**{t(lang, 'precautions')}:**")
            md += [f"- {p.text}{cite(p.citations)}" for p in prec]
            md += [f"- ⚠️ {n}" for n in notices]
        ap = v.applicability
        if any(ap.get(k) for k in ("crops", "regions", "seasons")):
            md.append(f"\n**{t(lang, 'applies_to')}:** " + "; ".join(
                f"{t(lang, label)}: {', '.join(ap[key])}"
                for key, label in (("crops", "crop"), ("regions", "region"), ("seasons", "season"))
                if ap.get(key)
            ))
        if v.missing_information:
            md.append(f"\n**{t(lang, 'not_covered')}:**")
            md += [f"- {m}" for m in v.missing_information]
        if v.follow_up_question:
            md.append(f"\n{v.follow_up_question}")
        if citations:
            md.append(f"\n**{t(lang, 'sources')}:**")
            for c in citations:
                year = c.publication_date.year if c.publication_date else "n.d."
                pages = f", p. {c.page_start}" + (f"-{c.page_end}" if c.page_end and c.page_end != c.page_start else "") if c.page_start else ""
                md.append(f"- [{c.id}] {c.title or 'Untitled'} — {c.source_type.upper()}"
                          f"{', ' + c.publisher if c.publisher else ''} ({year}){pages}. {c.source_uri}")
        return "\n".join(md)


def _parse_json(text: str) -> dict:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if not m:
            raise LLMOutputParseError("Answer is not JSON") from None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise LLMOutputParseError("Answer is not valid JSON") from exc
    if not isinstance(data, dict):
        raise LLMOutputParseError("Answer JSON is not an object")
    return data
