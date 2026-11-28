"""Document-level metadata enrichment (classification, entities, geography, season, date)."""

from __future__ import annotations

from app.domain.enums import SourceType
from app.domain.models import DocumentProfile, EntitySet, ParsedDocument, RawDocument
from app.ingestion.enrichment.classifier import (
    RuleBasedDocumentClassifier,
    detect_language,
    extract_publication_date,
    parse_date_hint,
)
from app.ingestion.enrichment.lexicon import AgriLexicon


class MetadataEnricher:
    """Combines operator-supplied hints (highest priority) with deterministic extraction."""

    def __init__(self, lexicon: AgriLexicon, classifier: RuleBasedDocumentClassifier) -> None:
        self.lexicon = lexicon
        self.classifier = classifier

    def enrich(self, raw: RawDocument, parsed: ParsedDocument) -> DocumentProfile:
        text = parsed.full_text
        title = parsed.title or ""
        entities = self.lexicon.extract(f"{title}\n{text[:200_000]}")
        hints = raw.hints

        # Geography: explicit hints win. Otherwise, only *title/heading* mentions are treated as
        # coverage; a state merely mentioned in body text is not evidence that the document
        # applies there (e.g. "first reported in Karnataka").
        states = {self.lexicon.canonicalize("locations", s) or s.lower() for s in hints.get("states", [])}
        if not states:
            heading_text = " ".join([title] + [" ".join(s.heading_path) for s in parsed.sections])
            states = self.lexicon.extract(heading_text).locations

        seasons = {self.lexicon.canonicalize("seasons", s) or s.lower() for s in hints.get("seasons", [])}
        if not seasons:
            seasons = entities.seasons

        if hints.get("crops"):
            hinted = {self.lexicon.canonicalize("crops", c) or c.lower() for c in hints["crops"]}
            entities = entities.merge(EntitySet(crops=hinted))

        publication_date = parse_date_hint(hints.get("publication_date")) or extract_publication_date(
            text
        )
        language = hints.get("language") or parsed.language or detect_language(text)
        doc_type = self.classifier.classify(
            text, SourceType(raw.source_type), hint=hints.get("document_type")
        )
        return DocumentProfile(
            document_type=doc_type,
            entities=entities,
            publication_date=publication_date,
            language=language,
            states={s for s in states if s},
            seasons={s for s in seasons if s},
        )
