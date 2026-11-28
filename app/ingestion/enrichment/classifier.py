"""Rule-based document classification, language detection and publication-date extraction.

Deterministic on purpose: these are high-volume tasks where an LLM adds cost and
non-determinism without a demonstrated accuracy benefit. Each rule is a weighted keyword cue;
the source type supplies a prior. Swap in a trained classifier behind the same interface once a
labelled set exists.
"""

from __future__ import annotations

import re
from datetime import date

from app.domain.enums import DocumentType, SourceType

_CUES: dict[DocumentType, list[tuple[str, float]]] = {
    DocumentType.PESTICIDE_REGISTRATION: [
        (r"registration (no|number|certificate)", 3.0),
        (r"registered (for|under|use)", 2.0),
        (r"insecticides act", 3.0),
        (r"waiting period", 1.5),
        (r"formulation", 1.0),
        (r"\ba\.?\s?i\.?\b", 0.5),
        (r"label claim", 2.0),
    ],
    DocumentType.PEST_DISEASE_ADVISORY: [
        (r"\b(pest|insect|disease|infestation|symptom)s?\b", 1.0),
        (r"\b(spray|control|management)\b", 0.8),
        (r"\b(etl|economic threshold)\b", 2.0),
        (r"\bipm\b|integrated pest management", 2.0),
        (r"fungicide|insecticide|herbicide|pesticide", 1.0),
    ],
    DocumentType.FERTILIZER_RECOMMENDATION: [
        (r"\b(fertili[sz]er|nutrient|manure)s?\b", 1.0),
        (r"\bkg\s*(n|p2o5|k2o)\b|\bn\s*:\s*p\s*:\s*k\b|\bnpk\b", 2.0),
        (r"soil test|soil health card", 2.0),
        (r"\b(nitrogen|phosphorus|potassium|micronutrient)\b", 0.8),
    ],
    DocumentType.SEASONAL_ADVISORY: [
        (r"agro[- ]?(met|advisory)|weather (forecast|based)", 3.0),
        (r"\badvisory\b", 1.5),
        (r"\b(this|coming|next) week\b|\bweekly\b", 1.5),
        (r"rainfall|temperature|humidity", 0.8),
    ],
    DocumentType.VARIETY_INFORMATION: [
        (r"\bvariet(y|ies)\b|\bcultivar", 1.2),
        (r"released (in|by|for)|notified", 1.5),
        (r"yield potential|maturity duration|days to maturity", 1.5),
        (r"\bhybrid\b", 0.8),
    ],
    DocumentType.RESEARCH_PUBLICATION: [
        (r"\babstract\b", 2.0),
        (r"materials and methods|\bmethodology\b", 2.5),
        (r"\breferences\b|\bet al\.", 1.5),
        (r"\b(results and discussion|conclusion)\b", 1.5),
    ],
    DocumentType.CROP_MANAGEMENT: [
        (r"package of practices|cultivation practices|crop production", 3.0),
        (r"\b(sowing|seed rate|spacing|irrigation|harvest(ing)?|land preparation)\b", 1.0),
        (r"\bweed (management|control)\b", 0.8),
    ],
}

_COMPILED = {
    dt: [(re.compile(p, re.IGNORECASE), w) for p, w in cues] for dt, cues in _CUES.items()
}

_SOURCE_PRIOR: dict[SourceType, dict[DocumentType, float]] = {
    SourceType.CIBRC: {DocumentType.PESTICIDE_REGISTRATION: 4.0},
    SourceType.KVK: {DocumentType.SEASONAL_ADVISORY: 1.0, DocumentType.CROP_MANAGEMENT: 0.5},
    SourceType.ICAR: {DocumentType.CROP_MANAGEMENT: 0.5, DocumentType.RESEARCH_PUBLICATION: 0.5},
}


class RuleBasedDocumentClassifier:
    def __init__(self, min_score: float = 2.0, sample_chars: int = 20_000) -> None:
        self.min_score = min_score
        self.sample_chars = sample_chars

    def scores(self, text: str, source_type: SourceType) -> dict[DocumentType, float]:
        sample = text[: self.sample_chars]
        scores: dict[DocumentType, float] = {}
        for dt, cues in _COMPILED.items():
            s = 0.0
            for pattern, weight in cues:
                hits = len(pattern.findall(sample))
                if hits:
                    # Diminishing returns: repeated cues should not dominate.
                    s += weight * min(1.0 + 0.25 * (hits - 1), 2.0)
            s += _SOURCE_PRIOR.get(source_type, {}).get(dt, 0.0)
            scores[dt] = s
        return scores

    def classify(self, text: str, source_type: SourceType, hint: str | None = None) -> DocumentType:
        if hint:
            try:
                return DocumentType(hint)
            except ValueError:
                pass
        scores = self.scores(text, source_type)
        best, best_score = max(scores.items(), key=lambda kv: kv[1])
        return best if best_score >= self.min_score else DocumentType.GENERAL


_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """Return 'hi' when Devanagari dominates the letters, else 'en'.

    Deliberately simple and deterministic. Romanised Hindi ("gehun me khad") is classified as
    'en' script-wise; the query pipeline treats language preference separately.
    """
    sample = text[:20_000]
    dev = len(_DEVANAGARI.findall(sample))
    lat = len(_LATIN.findall(sample))
    if dev + lat == 0:
        return "en"
    return "hi" if dev / (dev + lat) >= 0.3 else "en"


_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_DATE_PATTERNS = [
    # "Published: March 2021", "Publication date: 12 March 2021"
    re.compile(
        r"(?:published|publication date|date of publication|issued on|revised on)\s*[:\-]?\s*"
        r"(?:(\d{1,2})\s+)?([A-Za-z]{3,9})\.?,?\s+((?:19|20)\d{2})",
        re.IGNORECASE,
    ),
    # ISO-like dates near a publication keyword
    re.compile(
        r"(?:published|publication date|dated)\s*[:\-]?\s*((?:19|20)\d{2})-(\d{2})-(\d{2})",
        re.IGNORECASE,
    ),
    # "© 2020 ICAR" / "Copyright 2019"
    re.compile(r"(?:©|copyright)\s*((?:19|20)\d{2})", re.IGNORECASE),
]


def extract_publication_date(text: str, *, max_year: int | None = None) -> date | None:
    """Conservative extraction: only explicit publication cues, never arbitrary years in text."""
    max_year = max_year or date.today().year
    head = text[:8000]
    m = _DATE_PATTERNS[0].search(head)
    if m:
        month = _MONTHS.get(m.group(2)[:3].lower())
        year = int(m.group(3))
        if month and 1950 <= year <= max_year:
            day = int(m.group(1)) if m.group(1) else 1
            try:
                return date(year, month, day)
            except ValueError:
                return date(year, month, 1)
    m = _DATE_PATTERNS[1].search(head)
    if m:
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if 1950 <= d.year <= max_year:
                return d
        except ValueError:
            pass
    m = _DATE_PATTERNS[2].search(head)
    if m and 1950 <= int(m.group(1)) <= max_year:
        return date(int(m.group(1)), 1, 1)
    return None


def parse_date_hint(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    s = str(value).strip()
    for fmt_len, parts in ((10, 3), (7, 2), (4, 1)):
        if len(s) >= fmt_len:
            try:
                bits = [int(x) for x in s[:fmt_len].split("-")]
                if len(bits) == parts:
                    return date(bits[0], bits[1] if parts > 1 else 1, bits[2] if parts > 2 else 1)
            except ValueError:
                continue
    return None
