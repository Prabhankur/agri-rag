"""Agricultural lexicon: canonical entity names + aliases, compiled into fast matchers.

Deterministic dictionary matching is used instead of an LLM/NER model because it is cheap,
auditable, reproducible and good enough for a closed vocabulary of crops, pests and chemicals.
Its recall is bounded by lexicon coverage (see docs/ASSUMPTIONS.md).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path

from app.domain.models import ENTITY_FIELDS, EntitySet

# Boundaries that work for both Latin and Devanagari (``\b`` breaks on Devanagari matras).
_LEFT = r"(?<![0-9A-Za-zऀ-ॿ_])"
_RIGHT = r"(?![0-9A-Za-zऀ-ॿ_])"


def normalize_for_matching(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace("‌", "").replace("‍", "")  # ZWNJ / ZWJ
    return re.sub(r"[\s\-_/]+", " ", text)


@dataclass(frozen=True, slots=True)
class _Matcher:
    pattern: re.Pattern[str]
    alias_to_canonical: dict[str, str]


class AgriLexicon:
    def __init__(self, data: dict) -> None:
        self._data = data
        self._matchers: dict[str, _Matcher] = {}
        self._cs_matchers: dict[str, _Matcher] = {}
        self._canonical: dict[str, set[str]] = {}
        self._aliases_of: dict[str, dict[str, list[str]]] = {}
        for field in ENTITY_FIELDS:
            mapping: dict[str, str] = {}
            aliases_of: dict[str, list[str]] = {}
            for canonical, aliases in (data.get(field) or {}).items():
                # Display form keeps hyphens/commas ("lambda-cyhalothrin", "2,4-d").
                canon = unicodedata.normalize("NFC", canonical).strip().lower()
                mapping[normalize_for_matching(canonical)] = canon
                aliases_of[canon] = []
                for alias in aliases:
                    a = normalize_for_matching(alias)
                    mapping[a] = canon
                    aliases_of[canon].append(alias)
            self._canonical[field] = set(aliases_of)
            self._aliases_of[field] = aliases_of
            if mapping:
                self._matchers[field] = self._compile(mapping, flags=0)
            cs = (data.get("case_sensitive_aliases") or {}).get(field) or {}
            if cs:
                cs_map = {alias: unicodedata.normalize("NFC", c).strip().lower() for alias, c in cs.items()}
                self._cs_matchers[field] = self._compile(cs_map, flags=0, escape_case=True)

    @staticmethod
    def _compile(mapping: dict[str, str], *, flags: int, escape_case: bool = False) -> _Matcher:
        # Longest alias first so "green gram" wins over shorter overlapping aliases.
        alts = sorted(mapping, key=len, reverse=True)
        body = "|".join(re.escape(a).replace(r"\ ", r"[\s\-_/]+") for a in alts)
        return _Matcher(re.compile(f"{_LEFT}(?:{body}){_RIGHT}", flags), mapping)

    @classmethod
    def load(cls, path: Path | None = None) -> AgriLexicon:
        if path is not None:
            return cls(json.loads(Path(path).read_text(encoding="utf-8")))
        raw = resources.files("app.resources").joinpath("agri_lexicon.json").read_text("utf-8")
        return cls(json.loads(raw))

    def extract(self, text: str) -> EntitySet:
        norm = normalize_for_matching(text)
        found: dict[str, set[str]] = {f: set() for f in ENTITY_FIELDS}
        for field, matcher in self._matchers.items():
            for m in matcher.pattern.finditer(norm):
                key = normalize_for_matching(m.group(0))
                canonical = matcher.alias_to_canonical.get(key)
                if canonical:
                    found[field].add(canonical)
        # Acronyms (UP, FAW, DAP) are matched case-sensitively on the original text.
        nfc = unicodedata.normalize("NFC", text)
        for field, matcher in self._cs_matchers.items():
            for m in matcher.pattern.finditer(nfc):
                found[field].add(matcher.alias_to_canonical[m.group(0)])
        return EntitySet(**found)

    def canonical_names(self, field: str) -> set[str]:
        return self._canonical.get(field, set())

    def aliases(self, field: str, canonical: str) -> list[str]:
        return self._aliases_of.get(field, {}).get(canonical, [])

    def canonicalize(self, field: str, value: str) -> str | None:
        """Map a free-text value (e.g. from an API filter or LLM output) to a canonical name."""
        matcher = self._matchers.get(field)
        if matcher is None:
            return None
        return matcher.alias_to_canonical.get(normalize_for_matching(value).strip())

    def expansion_terms(self, entities: EntitySet) -> list[str]:
        """Canonical names + aliases for query expansion in BM25 (bridges Hindi ↔ English)."""
        terms: list[str] = []
        for field in ENTITY_FIELDS:
            for canonical in sorted(getattr(entities, field)):
                terms.append(canonical)
                terms.extend(self.aliases(field, canonical))
        return terms


@lru_cache(maxsize=4)
def get_lexicon(path: str | None = None) -> AgriLexicon:
    return AgriLexicon.load(Path(path) if path else None)
