"""Source profiles: the only place that knows source-specific conventions (ICAR / KVK / CIBRC).

Adding a new knowledge source = adding a ``sources`` row and (optionally) a profile class
registered here. The pipeline, parsers, chunker and retrieval stay untouched (Open/Closed).
"""

from __future__ import annotations

import re
from dataclasses import replace

from app.domain.enums import DocumentType, SourceType
from app.domain.models import DocumentProfile, ParsedDocument, RawDocument
from app.ingestion.parsers.tabular import HeaderMapper


class SourceProfile:
    code: str = "other"
    source_type: SourceType = SourceType.OTHER
    default_publisher: str | None = None

    def default_hints(self) -> dict:
        return {"publisher": self.default_publisher} if self.default_publisher else {}

    def header_mapper(self) -> HeaderMapper | None:
        return None

    def refine(
        self, raw: RawDocument, parsed: ParsedDocument, profile: DocumentProfile
    ) -> tuple[DocumentProfile, dict, list[str]]:
        """Return (profile, extra_metadata, warnings)."""
        return profile, {}, []


class IcarProfile(SourceProfile):
    code = "icar"
    source_type = SourceType.ICAR
    default_publisher = "ICAR"
    _INSTITUTE = re.compile(r"\bICAR[-–\s]+([A-Z][A-Za-z&,\s]{3,80}?(?:Institute|Centre|Center|Directorate|Bureau)[A-Za-z\s]{0,40})")

    def refine(self, raw, parsed, profile):  # type: ignore[no-untyped-def]
        meta: dict = {}
        m = self._INSTITUTE.search(parsed.full_text[:5000])
        if m:
            meta["institute"] = m.group(0).strip()[:200]
        # Empty `states` on an ICAR document means national applicability.
        meta["coverage"] = "regional" if profile.states else "national"
        return profile, meta, []


class KvkProfile(SourceProfile):
    code = "kvk"
    source_type = SourceType.KVK
    default_publisher = "Krishi Vigyan Kendra"
    _KVK = re.compile(r"Krishi Vigyan Kendra[,\s\-–]+([A-Z][A-Za-z\s]{2,40}?)(?:[,\n(]|$)", re.MULTILINE)

    def refine(self, raw, parsed, profile):  # type: ignore[no-untyped-def]
        meta: dict = {}
        warnings: list[str] = []
        district = raw.hints.get("districts") or raw.hints.get("kvk_name")
        if not district:
            m = self._KVK.search(parsed.full_text[:5000])
            if m:
                district = m.group(1).strip()
        if district:
            meta["kvk_location"] = district
        if not profile.states:
            warnings.append(
                "KVK advisory without state metadata: geographic relevance cannot be applied; "
                "supply `states` in a sidecar .meta.json"
            )
        meta["coverage"] = "local"
        return profile, meta, warnings


class CibrcProfile(SourceProfile):
    code = "cibrc"
    source_type = SourceType.CIBRC
    default_publisher = "Central Insecticides Board & Registration Committee"

    # Map heterogeneous column headers to stable labels. Columns carrying units (dose, waiting
    # period) keep their ORIGINAL header text, because the unit lives in the header.
    _MAP = [
        (re.compile(r"waiting|pre-?harvest|phi", re.I), None),
        (re.compile(r"dos(e|age)|quantity|a\.?\s?i\.?|formulation\s*\(", re.I), None),
        (re.compile(r"dilution|water", re.I), None),
        (re.compile(r"insecticide|pesticide|fungicide|herbicide|chemical|technical", re.I), "Pesticide"),
        (re.compile(r"formulation", re.I), "Formulation"),
        (re.compile(r"\bcrops?\b", re.I), "Crop"),
        (re.compile(r"\bpests?\b|disease|weed|target|\binsects?\b", re.I), "Target pest/disease"),
        (re.compile(r"reg(istration|n)?\.?\s*(no|number)", re.I), "Registration number"),
    ]

    def header_mapper(self) -> HeaderMapper:
        def mapper(headers: list[str]) -> list[str]:
            out = []
            for i, h in enumerate(headers):
                label = h.strip() or f"Column {i + 1}"
                for pattern, canonical in self._MAP:
                    if pattern.search(h):
                        label = canonical or label
                        break
                out.append(label)
            return out

        return mapper

    def refine(self, raw, parsed, profile):  # type: ignore[no-untyped-def]
        meta = {"regulatory": True, "coverage": "national"}
        if parsed.metadata.get("tabular") and profile.document_type == DocumentType.GENERAL:
            profile = replace(profile, document_type=DocumentType.PESTICIDE_REGISTRATION)
        warnings = []
        if profile.publication_date is None:
            warnings.append(
                "CIBRC document without publication/as-of date: registration status may be "
                "outdated; supply `publication_date` in a sidecar .meta.json"
            )
        return profile, meta, warnings


class SourceProfileRegistry:
    def __init__(self) -> None:
        self._profiles: dict[str, SourceProfile] = {}
        for p in (IcarProfile(), KvkProfile(), CibrcProfile()):
            self.register(p)

    def register(self, profile: SourceProfile) -> None:
        self._profiles[profile.code] = profile

    def get(self, code: str, source_type: str | None = None) -> SourceProfile:
        if code in self._profiles:
            return self._profiles[code]
        generic = SourceProfile()
        generic.code = code
        if source_type:
            generic.source_type = SourceType(source_type)
        return generic
