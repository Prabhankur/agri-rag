"""Stage 1 — query understanding and reformulation.

Two layers:
1. **Deterministic analysis** (always runs, no cost): language, lexicon entities, rule-based
   intent, metadata filters, dictionary-based query expansion.
2. **LLM analysis** (``llm`` mode, or ``auto`` when the deterministic pass is weak — romanised
   Hindi, no entities found, long or vague questions): intent, translated entities and an English
   search query.

Every LLM output is **validated against the original question**: entities must be attested in the
question (directly or via a lexicon alias), and the reformulated query/keywords may not introduce
numbers or chemical names the farmer did not write. Anything unsupported is dropped and the
deterministic value is used instead. The original query is always preserved and always searched.
"""

from __future__ import annotations

import json
import re

from app.core.config import GenerationSettings
from app.core.exceptions import AgriRAGError
from app.core.injection import neutralize_markup
from app.core.logging import get_logger
from app.domain.enums import Intent
from app.domain.models import ENTITY_FIELDS, EntitySet, MetadataFilter, QueryAnalysis
from app.generation.language import detect_query_language
from app.generation.prompts.templates import QUERY_UNDERSTANDING_SCHEMA, QUERY_UNDERSTANDING_SYSTEM
from app.ingestion.enrichment.lexicon import AgriLexicon, normalize_for_matching
from app.llm.base import LLMMessage, LLMRequest
from app.llm.router import LLMRouter

log = get_logger(__name__)

_INTENT_RULES: list[tuple[Intent, re.Pattern[str]]] = [
    (Intent.PESTICIDE_REGULATION, re.compile(
        r"\b(registered|registration|banned|ban|approved|label claim|cibrc|legal|allowed)\b|प्रतिबंधित|पंजीकृत", re.I)),
    (Intent.VARIETY_SELECTION, re.compile(r"\b(variety|varieties|cultivar|hybrid|kism|kisam)\b|किस्म|प्रजाति", re.I)),
    (Intent.NUTRIENT_MANAGEMENT, re.compile(
        r"\b(fertili[sz]er|nutrient|manure|khad|urea|dap|npk|deficiency|compost)\b|खाद|उर्वरक", re.I)),
    (Intent.IRRIGATION, re.compile(r"\b(irrigat\w*|water(ing)?|sinchai|drip|sprinkler)\b|सिंचाई|पानी", re.I)),
    (Intent.WEATHER_SEASON, re.compile(r"\b(weather|rain|monsoon|frost|heat ?wave|mausam|forecast)\b|मौसम|बारिश|पाला", re.I)),
    (Intent.CROP_MANAGEMENT, re.compile(
        r"\b(sow\w*|seed rate|spacing|harvest\w*|cultivat\w*|nursery|transplant\w*|weed\w*|buvai|bowai)\b|बुवाई|कटाई|रोपाई", re.I)),
]
_AGRI_HINT = re.compile(
    r"\b(crop|farm\w*|field|soil|plant\w*|leaf|leaves|yield|pest|insect|disease|spray|kheti|fasal|"
    r"kisan|agri\w*)\b|फसल|खेत|किसान|कीट|रोग|मिट्टी|पौध", re.I)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


class QueryUnderstanding:
    def __init__(
        self, lexicon: AgriLexicon, router: LLMRouter | None, settings: GenerationSettings
    ) -> None:
        self.lexicon = lexicon
        self.router = router
        self.settings = settings

    # ------------------------------------------------------------------ public
    async def analyze(
        self, query: str, *, language: str | None = None, request_id: str | None = None,
        explicit_filters: MetadataFilter | None = None,
    ) -> QueryAnalysis:
        base = self._deterministic(query, language)
        if explicit_filters is not None:
            base.filters = _merge_filters(base.filters, explicit_filters)
        if not self._should_use_llm(base):
            return base
        try:
            return await self._with_llm(base, request_id)
        except AgriRAGError as exc:  # LLM unavailable/invalid → deterministic result is still valid
            log.warning("query_understanding_llm_failed", error=exc.code)
            base.warnings.append("query_understanding_llm_unavailable")
            return base

    # ------------------------------------------------------------------ deterministic
    def _deterministic(self, query: str, language: str | None) -> QueryAnalysis:
        lang = language or detect_query_language(query)
        entities = self.lexicon.extract(query)
        intent = self._rule_intent(query, entities)
        expansion = self.lexicon.expansion_terms(entities)
        canon = " ".join(sorted({c for f in ENTITY_FIELDS for c in getattr(entities, f)}))
        needs_clar, clar_q = self._clarification_rule(intent, entities)
        return QueryAnalysis(
            original_query=query,
            language=lang if lang in self.settings.supported_languages else "en",
            intent=intent,
            entities=entities,
            dense_query=f"{query} {canon}".strip(),
            sparse_query=" ".join([query, *expansion]),
            filters=MetadataFilter(
                crops=set(entities.crops), states=set(entities.locations), seasons=set(entities.seasons)
            ),
            needs_clarification=needs_clar,
            clarification_question=clar_q,
        )

    def _rule_intent(self, query: str, e: EntitySet) -> Intent:
        if e.pesticides and _INTENT_RULES[0][1].search(query):
            return Intent.PESTICIDE_REGULATION
        if e.pests:
            return Intent.PEST_MANAGEMENT
        if e.diseases:
            return Intent.DISEASE_MANAGEMENT
        for intent, pattern in _INTENT_RULES:
            if pattern.search(query):
                return intent
        if e.fertilizers:
            return Intent.NUTRIENT_MANAGEMENT
        if e.pesticides:
            return Intent.PEST_MANAGEMENT
        if not e.is_empty() or _AGRI_HINT.search(query):
            return Intent.CROP_MANAGEMENT if e.crops else Intent.GENERAL_INFORMATION
        return Intent.GENERAL_INFORMATION

    @staticmethod
    def _clarification_rule(intent: Intent, e: EntitySet) -> tuple[bool, str | None]:
        """Chemical-control questions with no crop AND no target problem are unsafe to answer."""
        chemical_intent = intent in (Intent.PEST_MANAGEMENT, Intent.DISEASE_MANAGEMENT)
        if chemical_intent and not e.crops and not (e.pests or e.diseases):
            return True, None
        return False, None

    def _should_use_llm(self, a: QueryAnalysis) -> bool:
        mode = self.settings.query_understanding_mode
        if self.router is None or not self.router.available() or mode == "rules":
            return False
        if mode == "llm":
            return True
        romanised_hi = a.language == "hi" and not re.search(r"[ऀ-ॿ]", a.original_query)
        return (
            a.entities.is_empty()
            or romanised_hi
            or len(a.original_query.split()) > 25
            or a.intent == Intent.GENERAL_INFORMATION
        )

    # ------------------------------------------------------------------ LLM
    async def _with_llm(self, base: QueryAnalysis, request_id: str | None) -> QueryAnalysis:
        assert self.router is not None
        req = LLMRequest(
            messages=[
                LLMMessage("system", QUERY_UNDERSTANDING_SYSTEM),
                LLMMessage("user", f"<question>{neutralize_markup(base.original_query)}</question>"),
            ],
            task="query_understanding",
            temperature=0.0,
            max_output_tokens=600,
            json_mode=True,
            json_schema=QUERY_UNDERSTANDING_SCHEMA,
            request_id=request_id,
        )
        resp = await self.router.generate(req)
        try:
            data = json.loads(_strip_fences(resp.text))
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except (json.JSONDecodeError, ValueError):
            base.warnings.append("query_understanding_unparseable")
            return base
        return self._merge_validated(base, data)

    def _merge_validated(self, base: QueryAnalysis, data: dict) -> QueryAnalysis:
        q_norm = normalize_for_matching(base.original_query)
        warnings = list(base.warnings)
        merged = EntitySet(**{f: set(getattr(base.entities, f)) for f in ENTITY_FIELDS})
        for field in ENTITY_FIELDS:
            for raw in data.get(field) or []:
                if not isinstance(raw, str) or not raw.strip():
                    continue
                canonical = self.lexicon.canonicalize(field, raw)
                attested = (
                    (canonical is not None and canonical in getattr(base.entities, field))
                    or normalize_for_matching(raw) in q_norm
                    or (canonical is not None and any(
                        normalize_for_matching(a) in q_norm for a in self.lexicon.aliases(field, canonical)
                    ))
                )
                if attested:
                    getattr(merged, field).add(canonical or normalize_for_matching(raw))
                else:
                    warnings.append(f"dropped_unattested_{field}")

        intent = base.intent
        try:
            llm_intent = Intent(data.get("intent", ""))
            # Rules win when they found concrete pests/diseases; otherwise trust the LLM.
            if base.intent in (Intent.GENERAL_INFORMATION, Intent.CROP_MANAGEMENT) or base.entities.is_empty():
                intent = llm_intent
        except ValueError:
            pass
        if data.get("out_of_scope") is True and merged.is_empty() and not _AGRI_HINT.search(base.original_query):
            intent = Intent.OUT_OF_SCOPE

        allowed_chem = {c for c in merged.pesticides | merged.fertilizers}
        search_q = str(data.get("search_query_en") or "").strip()
        if search_q and not self._introduces_facts(search_q, base.original_query, allowed_chem):
            dense_query = f"{base.original_query}\n{search_q}"
        else:
            if search_q:
                warnings.append("rejected_unsupported_reformulation")
            dense_query = base.dense_query
        keywords = [
            k for k in (data.get("keywords") or [])[:8]
            if isinstance(k, str) and not self._introduces_facts(k, base.original_query, allowed_chem)
        ]
        canon = " ".join(sorted({c for f in ENTITY_FIELDS for c in getattr(merged, f)}))
        sparse_query = " ".join(
            [base.original_query, search_q if dense_query != base.dense_query else "", *keywords,
             *self.lexicon.expansion_terms(merged)]
        )
        needs_clar = bool(data.get("needs_clarification")) or self._clarification_rule(intent, merged)[0]
        clar_q = data.get("clarification_question") if isinstance(data.get("clarification_question"), str) else None
        return QueryAnalysis(
            original_query=base.original_query,
            language=base.language,
            intent=intent,
            entities=merged,
            dense_query=f"{dense_query} {canon}".strip(),
            sparse_query=sparse_query,
            filters=_merge_filters(
                base.filters,
                MetadataFilter(crops=set(merged.crops), states=set(merged.locations), seasons=set(merged.seasons)),
            ),
            needs_clarification=needs_clar,
            clarification_question=clar_q[:300] if clar_q else None,
            used_llm=True,
            warnings=warnings,
        )

    def _introduces_facts(self, text: str, original: str, allowed_chemicals: set[str]) -> bool:
        """True if ``text`` contains numbers or chemical names absent from the original query."""
        orig_numbers = set(_NUMBER.findall(original))
        if any(n not in orig_numbers for n in _NUMBER.findall(text)):
            return True
        found = self.lexicon.extract(text)
        return bool((found.pesticides | found.fertilizers) - allowed_chemicals)


def _merge_filters(a: MetadataFilter, b: MetadataFilter) -> MetadataFilter:
    return MetadataFilter(
        crops=a.crops | b.crops,
        states=a.states | b.states,
        seasons=a.seasons | b.seasons,
        source_types=a.source_types | b.source_types,
        document_types=a.document_types | b.document_types,
        min_publication_year=b.min_publication_year or a.min_publication_year,
    )


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    return text
