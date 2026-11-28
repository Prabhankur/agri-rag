"""Structure-aware, recommendation-preserving hierarchical chunker.

Strategy (see docs/ARCHITECTURE.md §Chunking for the comparison with alternatives):

1. **Sections are hard boundaries.** A chunk never spans two headings, so "Wheat > Rust" text
   never bleeds into "Wheat > Aphids".
2. **Atomic units.** Within a section, blocks are grouped into units. A *recommendation span*
   (a block stating a dose, or naming an input + how to apply it, plus adjoining lines with
   method / precautions / waiting period) is one atomic unit and is never split unless it
   exceeds ``atomic_block_max_tokens``. Table rows are rendered "Header: value" so each row is a
   self-describing record and can be split between rows without losing column meaning.
3. **Parents** (≤ ``parent_max_tokens``) pack consecutive units of one section. They are given to
   the LLM as context.
4. **Children** (≈ ``child_target_tokens``) pack units within a parent. They are embedded and
   searched. Overlap is applied only between *non-atomic* prose, so a dosage is never
   duplicated half-way into a neighbouring chunk.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.config import ChunkingSettings
from app.core.injection import detect_injection
from app.domain.enums import BlockKind, ChunkKind
from app.domain.models import Block, ChunkDraft, EntitySet, ParsedDocument, Section
from app.ingestion.chunkers.base import Chunker
from app.ingestion.chunkers.text_utils import (
    TokenCounter,
    is_recommendation_continuation,
    is_recommendation_core,
    split_sentences,
)
from app.ingestion.enrichment.lexicon import AgriLexicon


@dataclass(slots=True)
class _Unit:
    text: str
    tokens: int
    atomic: bool = False
    is_table: bool = False
    is_recommendation: bool = False
    page_start: int | None = None
    page_end: int | None = None


@dataclass(slots=True)
class _SectionUnits:
    heading_path: list[str]
    units: list[_Unit] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(u.tokens for u in self.units)


class HierarchicalChunker(Chunker):
    def __init__(
        self, settings: ChunkingSettings, token_counter: TokenCounter, lexicon: AgriLexicon
    ) -> None:
        self.s = settings
        self.tc = token_counter
        self.lexicon = lexicon

    # ------------------------------------------------------------------ public
    def chunk(self, document: ParsedDocument) -> list[ChunkDraft]:
        sections = [self._units_for_section(sec) for sec in document.sections]
        sections = self._merge_tiny_sections([s for s in sections if s.units])
        drafts: list[ChunkDraft] = []
        parent_ord = 0
        child_ord = 0
        for sec in sections:
            for parent_units in self._pack(sec.units, self.s.parent_max_tokens):
                parent_text = "\n".join(u.text for u in parent_units)
                children = self._children(parent_units)
                parent_entities = self.lexicon.extract(
                    " ".join(sec.heading_path) + "\n" + parent_text
                )
                drafts.append(
                    ChunkDraft(
                        kind=ChunkKind.PARENT,
                        ordinal=parent_ord,
                        text=parent_text,
                        token_count=sum(u.tokens for u in parent_units),
                        heading_path=sec.heading_path,
                        page_start=_min_page(parent_units),
                        page_end=_max_page(parent_units),
                        entities=parent_entities,
                        is_recommendation_block=any(u.is_recommendation for u in parent_units),
                        contains_table=any(u.is_table for u in parent_units),
                        flags=_flags(parent_text),
                    )
                )
                for child_units, text in children:
                    # Children inherit section-level entities from their heading path (e.g. crop
                    # named only in "Rice > Stem borer"), plus their own mentions.
                    ents = self.lexicon.extract(" ".join(sec.heading_path) + "\n" + text)
                    drafts.append(
                        ChunkDraft(
                            kind=ChunkKind.CHILD,
                            ordinal=child_ord,
                            text=text,
                            token_count=self.tc.count(text),
                            heading_path=sec.heading_path,
                            page_start=_min_page(child_units),
                            page_end=_max_page(child_units),
                            entities=ents,
                            parent_ordinal=parent_ord,
                            is_recommendation_block=any(u.is_recommendation for u in child_units),
                            contains_table=any(u.is_table for u in child_units),
                            flags=_flags(text),
                        )
                    )
                    child_ord += 1
                parent_ord += 1
        return drafts

    # ------------------------------------------------------------------ units
    def _units_for_section(self, section: Section) -> _SectionUnits:
        out = _SectionUnits(heading_path=list(section.heading_path))
        heading_ents = self.lexicon.extract(" ".join(section.heading_path))
        blocks = section.blocks
        i = 0
        while i < len(blocks):
            block = blocks[i]
            if block.kind == BlockKind.TABLE:
                out.units.extend(self._table_units(block))
                i += 1
                continue
            if self._is_core(block, heading_ents):
                # Pull in a short lead-in line ("For control of stem borer:") if present.
                start = i
                if out.units and not out.units[-1].atomic and out.units[-1].tokens <= 60 and (
                    out.units[-1].text.rstrip().endswith(":")
                ):
                    lead = out.units.pop()
                    span_text = [lead.text]
                    span_tokens = lead.tokens
                    pages = [lead.page_start]
                else:
                    span_text, span_tokens, pages = [], 0, []
                j = start
                while j < len(blocks):
                    b = blocks[j]
                    if b.kind == BlockKind.TABLE:
                        break
                    if j > start and not (
                        b.kind == BlockKind.LIST_ITEM
                        or is_recommendation_continuation(b.text)
                        or self._is_core(b, heading_ents)
                    ):
                        break
                    t = self.tc.count(b.text)
                    if j > start and span_tokens + t > self.s.atomic_block_max_tokens:
                        break
                    span_text.append(b.text)
                    span_tokens += t
                    pages.append(b.page)
                    j += 1
                out.units.append(
                    _Unit(
                        text="\n".join(span_text),
                        tokens=span_tokens,
                        atomic=True,
                        is_recommendation=True,
                        page_start=_first([p for p in pages if p is not None]),
                        page_end=_last([p for p in pages if p is not None]),
                    )
                )
                i = j
                continue
            out.units.append(
                _Unit(block.text, self.tc.count(block.text), page_start=block.page, page_end=block.page)
            )
            i += 1
        return out

    def _is_core(self, block: Block, heading_ents: EntitySet) -> bool:
        ents = self.lexicon.extract(block.text)
        has_input = bool(
            ents.pesticides or ents.fertilizers or heading_ents.pesticides or heading_ents.fertilizers
        )
        return is_recommendation_core(block.text, has_input)

    def _table_units(self, block: Block) -> list[_Unit]:
        """Rows are self-describing lines; group them into units of ≤ child_target tokens."""
        units: list[_Unit] = []
        rows = [r for r in block.text.split("\n") if r.strip()]
        buf: list[str] = []
        buf_tokens = 0
        for row in rows:
            t = self.tc.count(row)
            if buf and buf_tokens + t > self.s.child_target_tokens:
                units.append(self._table_unit(buf, buf_tokens, block.page))
                buf, buf_tokens = [], 0
            buf.append(row)
            buf_tokens += t
        if buf:
            units.append(self._table_unit(buf, buf_tokens, block.page))
        return units

    def _table_unit(self, rows: list[str], tokens: int, page: int | None) -> _Unit:
        text = "\n".join(rows)
        return _Unit(
            text=text,
            tokens=tokens,
            atomic=True,
            is_table=True,
            is_recommendation=is_recommendation_core(text, True),
            page_start=page,
            page_end=page,
        )

    def _merge_tiny_sections(self, sections: list[_SectionUnits]) -> list[_SectionUnits]:
        """Fold sections below ``min_chunk_tokens`` into the next one (heading kept as text)."""
        merged: list[_SectionUnits] = []
        carry: list[_Unit] = []
        for sec in sections:
            if carry:
                sec.units = carry + sec.units
                carry = []
            if sec.tokens < self.s.min_chunk_tokens:
                heading = sec.heading_path[-1] if sec.heading_path else ""
                label = _Unit(f"{heading}:", self.tc.count(heading) + 1) if heading else None
                carry = ([label] if label else []) + sec.units
                continue
            merged.append(sec)
        if carry:
            if merged:
                merged[-1].units.extend(carry)
            else:
                merged.append(_SectionUnits(heading_path=sections[-1].heading_path, units=carry))
        return merged

    # ------------------------------------------------------------------ packing
    def _pack(self, units: list[_Unit], max_tokens: int) -> list[list[_Unit]]:
        groups: list[list[_Unit]] = []
        buf: list[_Unit] = []
        total = 0
        for u in units:
            if buf and total + u.tokens > max_tokens:
                groups.append(buf)
                buf, total = [], 0
            buf.append(u)
            total += u.tokens
        if buf:
            groups.append(buf)
        return groups

    def _children(self, units: list[_Unit]) -> list[tuple[list[_Unit], str]]:
        out: list[tuple[list[_Unit], str]] = []
        buf: list[_Unit] = []
        buf_tokens = 0
        overlap_prefix = ""

        def flush() -> None:
            nonlocal buf, buf_tokens, overlap_prefix
            if not buf:
                return
            body = "\n".join(u.text for u in buf)
            text = f"{overlap_prefix} {body}".strip() if overlap_prefix else body
            out.append((list(buf), text))
            last = buf[-1]
            overlap_prefix = "" if last.atomic else self._tail(last.text, self.s.child_overlap_tokens)
            buf, buf_tokens = [], 0

        for u in units:
            if u.tokens > self.s.child_max_tokens:
                flush()
                if u.atomic and u.tokens <= self.s.atomic_block_max_tokens:
                    out.append(([u], u.text))
                    overlap_prefix = ""
                else:
                    for piece in self._split_large(u):
                        out.append(([u], piece))
                    overlap_prefix = ""
                continue
            if buf and buf_tokens + u.tokens > self.s.child_target_tokens:
                flush()
            if u.atomic:
                overlap_prefix = ""  # never prepend partial prose to a recommendation/table unit
            buf.append(u)
            buf_tokens += u.tokens
        flush()

        # Fold a too-small trailing child into its predecessor when it fits.
        if len(out) >= 2:
            last_units, last_text = out[-1]
            prev_units, prev_text = out[-2]
            if (
                self.tc.count(last_text) < self.s.min_chunk_tokens
                and self.tc.count(prev_text) + self.tc.count(last_text) <= self.s.child_max_tokens
            ):
                out[-2] = (prev_units + last_units, f"{prev_text}\n{last_text}")
                out.pop()
        return out

    def _split_large(self, unit: _Unit) -> list[str]:
        """Split an oversized unit at sentence (or row) boundaries.

        For oversized recommendation spans the first sentence (usually naming the target crop /
        pest) is repeated at the head of every piece so no piece loses its applicability.
        """
        if unit.is_table:
            sentences = unit.text.split("\n")
        else:
            sentences = split_sentences(unit.text.replace("\n", " "))
        header = sentences[0] if unit.is_recommendation and len(sentences) > 1 else ""
        pieces: list[str] = []
        buf: list[str] = []
        tokens = 0
        target = self.s.child_target_tokens
        for sent in sentences:
            t = self.tc.count(sent)
            if buf and tokens + t > target:
                pieces.append(" ".join(buf))
                if unit.atomic:
                    buf = [f"(contd.) {header}"] if header else []
                else:
                    tail = self._tail(" ".join(buf), self.s.child_overlap_tokens)
                    buf = [tail] if tail else []
                tokens = sum(self.tc.count(b) for b in buf)
            buf.append(sent)
            tokens += t
        if buf:
            pieces.append(" ".join(buf))
        return [p for p in pieces if p.strip()]

    def _tail(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        sentences = split_sentences(text)
        tail: list[str] = []
        total = 0
        for sent in reversed(sentences):
            t = self.tc.count(sent)
            if total + t > max_tokens:
                break
            tail.insert(0, sent)
            total += t
        return " ".join(tail)


def _min_page(units: list[_Unit]) -> int | None:
    pages = [u.page_start for u in units if u.page_start is not None]
    return min(pages) if pages else None


def _max_page(units: list[_Unit]) -> int | None:
    pages = [u.page_end for u in units if u.page_end is not None]
    return max(pages) if pages else None


def _first(xs: list[int]) -> int | None:
    return xs[0] if xs else None


def _last(xs: list[int]) -> int | None:
    return xs[-1] if xs else None


def _flags(text: str) -> list[str]:
    return ["possible_prompt_injection"] if detect_injection(text) else []
