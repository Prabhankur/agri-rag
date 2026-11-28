"""Builds the evidence block for the answer prompt.

* Child chunks that share a parent are merged into one source (parent text gives the LLM the
  surrounding context — e.g. the crop named two paragraphs above the dose table).
* Retrieved text is treated as untrusted: tag-like characters are neutralised so a document
  cannot close the <source> element, and chunks matching injection patterns are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.injection import detect_injection, neutralize_markup
from app.domain.models import EvidenceChunk
from app.ingestion.chunkers.text_utils import TokenCounter


@dataclass(slots=True)
class SourceRef:
    sid: str
    chunks: list[EvidenceChunk]
    text: str

    @property
    def head(self) -> EvidenceChunk:
        return self.chunks[0]

    @property
    def source_type(self) -> str:
        return self.head.source_type

    @property
    def pages(self) -> tuple[int | None, int | None]:
        starts = [c.page_start for c in self.chunks if c.page_start is not None]
        ends = [c.page_end for c in self.chunks if c.page_end is not None]
        return (min(starts) if starts else None, max(ends) if ends else None)


@dataclass(slots=True)
class BuiltContext:
    sources: list[SourceRef]
    prompt_block: str
    excluded_chunk_ids: list[int] = field(default_factory=list)

    def by_id(self) -> dict[str, SourceRef]:
        return {s.sid: s for s in self.sources}


class ContextBuilder:
    def __init__(self, token_counter: TokenCounter, parent_max_tokens: int) -> None:
        self.tc = token_counter
        self.parent_max_tokens = parent_max_tokens

    def build(self, evidence: list[EvidenceChunk]) -> BuiltContext:
        groups: dict[tuple[int, int | None], list[EvidenceChunk]] = {}
        excluded: list[int] = []
        for ev in evidence:
            if "possible_prompt_injection" in ev.flags or detect_injection(ev.text):
                excluded.append(ev.chunk_id)
                continue
            key = (ev.document_id, ev.parent_id if ev.parent_id is not None else -ev.chunk_id)
            groups.setdefault(key, []).append(ev)

        sources: list[SourceRef] = []
        for i, chunks in enumerate(groups.values(), start=1):
            parent = chunks[0].parent_text
            if parent and self.tc.count(parent) <= self.parent_max_tokens and not detect_injection(parent):
                text = parent
            else:
                text = "\n…\n".join(c.text for c in chunks)
            sources.append(SourceRef(sid=f"S{i}", chunks=chunks, text=text))

        parts = []
        for s in sources:
            h = s.head
            p0, p1 = s.pages
            pages = f"{p0}" if p0 == p1 else f"{p0}-{p1}" if p0 else "n/a"
            attrs = {
                "id": s.sid,
                "source": h.source_type.upper(),
                "title": h.title or "untitled",
                "publisher": h.publisher or "unknown",
                "published": h.publication_date.isoformat() if h.publication_date else "unknown",
                "regions": ", ".join(h.states) or "not region-specific",
                "seasons": ", ".join(h.seasons) or "not season-specific",
                "crops": ", ".join(h.crops) or "unspecified",
                "section": " > ".join(h.heading_path) or "-",
                "pages": pages,
            }
            attr_str = " ".join(f'{k}="{neutralize_markup(str(v))[:200]}"' for k, v in attrs.items())
            parts.append(f"<source {attr_str}>\n{neutralize_markup(s.text)}\n</source>")
        block = "<sources>\n" + "\n".join(parts) + "\n</sources>"
        return BuiltContext(sources=sources, prompt_block=block, excluded_chunk_ids=excluded)
