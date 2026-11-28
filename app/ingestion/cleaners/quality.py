"""Data-quality gate applied to every parsed document before it is stored."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.config import IngestionSettings
from app.domain.models import ParsedDocument

_ALLOWED = re.compile(
    r"[A-Za-z0-9\sऀ-ॿ.,;:!?'\"()\[\]{}%/\\\-+*=&@#<>|_°±×–—•·…₹$€£^~`]"
)
# Legacy (non-Unicode) Hindi fonts such as Kruti Dev extract as Latin gibberish full of these.
_LEGACY_HINDI_MARKERS = re.compile(r"[¡¢¤¥¦§¨ª«¬®¯²³´µ¶¸¹º»¼½¾¿ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏ]")


@dataclass(slots=True)
class QualityReport:
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


class DocumentQualityChecker:
    def __init__(self, settings: IngestionSettings) -> None:
        self.settings = settings

    def check(self, doc: ParsedDocument) -> QualityReport:
        text = doc.full_text
        report = QualityReport(passed=True)
        n = len(text)
        report.metrics["chars"] = n
        if n < self.settings.min_text_chars:
            report.errors.append(
                f"too little extractable text ({n} chars < {self.settings.min_text_chars}); "
                "scanned PDFs need OCR"
            )
        if n:
            non_ws = re.sub(r"\s", "", text)
            garbage = sum(1 for ch in non_ws if not _ALLOWED.match(ch))
            ratio = garbage / max(len(non_ws), 1)
            report.metrics["garbage_ratio"] = round(ratio, 4)
            if ratio > self.settings.max_garbage_ratio:
                report.errors.append(f"garbage character ratio {ratio:.2f} indicates bad extraction")
            replacement = text.count("�") / max(n, 1)
            report.metrics["replacement_char_ratio"] = round(replacement, 4)
            if replacement > 0.01:
                report.errors.append("encoding errors (U+FFFD) in extracted text")
            legacy = len(_LEGACY_HINDI_MARKERS.findall(text)) / max(len(non_ws), 1)
            report.metrics["legacy_font_ratio"] = round(legacy, 4)
            if legacy > 0.05:
                report.errors.append(
                    "text looks like a legacy (non-Unicode) Hindi font; convert to Unicode first"
                )
            words = re.findall(r"\S+", text)
            avg = sum(len(w) for w in words) / max(len(words), 1)
            report.metrics["avg_word_len"] = round(avg, 2)
            if avg > 25:
                report.errors.append("abnormally long tokens: whitespace was lost during extraction")
        if not doc.sections:
            report.errors.append("no sections extracted")
        if not doc.title:
            report.warnings.append("no title detected")
        report.passed = not report.errors
        return report
