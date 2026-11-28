"""Deterministic post-generation verification ("trust, but verify" the LLM).

Incorrect pesticide or fertilizer advice can cause crop loss, poisoning or illegal use, so the
generated answer is checked claim-by-claim against the sources it cites:

* every claim must cite at least one source that was actually provided;
* every number in a claim (dose, dilution, interval, waiting period) must occur in the cited
  source text — the model may copy numbers, never compute or invent them;
* every pesticide / fertilizer name (lexicon + chemical-suffix heuristic) must occur in the
  cited sources;
* regulatory statements (registered / banned / approved) must cite a CIBRC source.

Failing claims are removed (never "fixed"), and each removal is recorded as a safety action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.domain.enums import AnswerStatus
from app.generation.context import SourceRef
from app.ingestion.cleaners.normalizer import digits_to_ascii
from app.ingestion.enrichment.lexicon import AgriLexicon, normalize_for_matching

_CITATION = re.compile(r"\[?\b(S\d{1,2})\b\]?")
_NUMBER = re.compile(r"(?<![A-Za-z])\d+(?:[.,]\d+)?")
_CHEM_SUFFIX = re.compile(
    r"\b[a-z][a-z\-]{3,}(?:fos|phos|thrin|azole|conazole|cide|prid|carb|methoxam|iprole|zeb|dazim|"
    r"strobin|amide|chlor|sulfuron|uron|fop|dim|ate)\b",
    re.IGNORECASE,
)
_REGULATORY = re.compile(
    r"\b(registered|registration|banned|ban|approved|prohibited|restricted|withdrawn|illegal|legal)\b"
    r"|पंजीकृत|प्रतिबंधित|अनुमोदित",
    re.IGNORECASE,
)
# Common English words matched by _CHEM_SUFFIX that are not chemicals.
_SUFFIX_STOP = {
    "indicate", "appropriate", "adequate", "immediate", "moderate", "accurate", "separate",
    "climate", "estimate", "ultimate", "alternate", "integrate", "candidate", "dilute", "update",
    "private", "delicate", "rate", "late", "state", "date", "plate", "create", "germinate",
    "irrigate", "cultivate", "eliminate", "accumulate", "evaluate", "regulate", "concentrate",
    "aggregate", "intermediate", "approximate", "deficiency", "decide", "provide", "guide",
    "outside", "inside", "beside", "aside", "wide", "pesticide", "insecticide", "fungicide",
    "herbicide", "weedicide", "acaricide", "nematicide", "rodenticide", "bactericide", "chloride",
    "hydrochloride", "residue", "include", "nitrate", "phosphate", "sulphate", "sulfate", "carbonate",
    "hydrate", "substrate", "complicate", "demonstrate", "translate", "considerate", "activate",
}


@dataclass(slots=True)
class AnswerPoint:
    text: str
    citations: list[str]
    type: str


@dataclass(slots=True)
class ValidatedAnswer:
    status: AnswerStatus
    summary: str
    points: list[AnswerPoint]
    applicability: dict[str, list[str]]
    missing_information: list[str]
    follow_up_question: str | None
    safety_actions: list[str] = field(default_factory=list)
    mentions_chemicals: bool = False
    chemical_without_cibrc: bool = False

    @property
    def cited_ids(self) -> list[str]:
        ids: list[str] = []
        for p in self.points:
            for c in p.citations:
                if c not in ids:
                    ids.append(c)
        for c in _CITATION.findall(self.summary):
            if c not in ids:
                ids.append(c)
        return ids


class AnswerSafetyValidator:
    def __init__(self, lexicon: AgriLexicon) -> None:
        self.lexicon = lexicon

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _numbers(text: str) -> set[str]:
        text = _CITATION.sub(" ", digits_to_ascii(text))
        return {n.replace(",", ".") for n in _NUMBER.findall(text)}

    @staticmethod
    def _suffix_chemicals(text: str) -> set[str]:
        return {m.lower() for m in _CHEM_SUFFIX.findall(text) if m.lower() not in _SUFFIX_STOP}

    def _pesticides(self, text: str) -> set[str]:
        return set(self.lexicon.extract(text).pesticides) | self._suffix_chemicals(text)

    def _chemicals(self, text: str) -> set[str]:
        ents = self.lexicon.extract(text)
        return set(ents.pesticides | ents.fertilizers) | self._suffix_chemicals(text)

    def check_claim(self, text: str, sources: list[SourceRef]) -> str | None:
        """Return a violation code, or None if the claim is supported."""
        if not sources:
            return "uncited_claim_removed"
        src_text = "\n".join(s.text for s in sources)
        src_numbers = self._numbers(src_text)
        if any(n not in src_numbers for n in self._numbers(text)):
            return "unsupported_number_removed"
        src_norm = normalize_for_matching(src_text)
        src_chems = self._chemicals(src_text)
        for chem in self._chemicals(text):
            if chem not in src_chems and normalize_for_matching(chem) not in src_norm:
                return "unsupported_chemical_removed"
        if _REGULATORY.search(text) and not any(s.source_type == "cibrc" for s in sources):
            return "regulatory_claim_without_cibrc_removed"
        return None

    # ------------------------------------------------------------------ main
    def validate(self, raw: dict, sources: dict[str, SourceRef]) -> ValidatedAnswer:
        actions: list[str] = []
        points: list[AnswerPoint] = []
        mentions_chem = False
        chem_without_cibrc = False
        for item in raw.get("points") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            cited = [c for c in (item.get("citations") or []) if isinstance(c, str)]
            cited += [c for c in _CITATION.findall(text) if c not in cited]
            valid = [c for c in cited if c in sources]
            if len(valid) < len(cited):
                actions.append("invalid_citation_dropped")
            violation = self.check_claim(text, [sources[c] for c in valid])
            if violation:
                actions.append(violation)
                continue
            raw_type = item.get("type")
            ptype = str(raw_type) if raw_type in ("recommendation", "information", "precaution") else "information"
            if self._pesticides(text) and ptype in ("recommendation", "precaution"):
                mentions_chem = True
                if not any(sources[c].source_type == "cibrc" for c in valid):
                    chem_without_cibrc = True
            points.append(AnswerPoint(text=text, citations=valid, type=ptype))

        summary = str(raw.get("summary") or "").strip()
        summary_cites = [c for c in _CITATION.findall(summary) if c in sources]
        if summary:
            support = [sources[c] for c in summary_cites] or [sources[c] for p in points for c in p.citations]
            violation = self.check_claim(summary, support)
            if violation:
                actions.append(f"summary_{violation}")
                summary = ""

        try:
            status = AnswerStatus(raw.get("status", "answered"))
        except ValueError:
            status = AnswerStatus.ANSWERED
        if not points and not summary:
            status = AnswerStatus.INSUFFICIENT_EVIDENCE
        elif actions and status == AnswerStatus.ANSWERED and any(a.endswith("_removed") for a in actions):
            status = AnswerStatus.PARTIAL

        applic_raw = raw.get("applicability")
        applic: dict = applic_raw if isinstance(applic_raw, dict) else {}
        return ValidatedAnswer(
            status=status,
            summary=summary,
            points=points,
            applicability={k: [str(x) for x in (applic.get(k) or [])][:10] for k in ("crops", "regions", "seasons")},
            missing_information=[str(x) for x in (raw.get("missing_information") or [])][:10],
            follow_up_question=(str(raw["follow_up_question"])[:300] if raw.get("follow_up_question") else None),
            safety_actions=actions,
            mentions_chemicals=mentions_chem,
            chemical_without_cibrc=chem_without_cibrc,
        )
