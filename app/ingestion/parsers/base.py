from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import PurePosixPath

from app.core.exceptions import UnsupportedDocumentError
from app.domain.enums import BlockKind
from app.domain.models import Block, ParsedDocument, RawDocument, Section

_LIST_MARKER = re.compile(r"^\s*(?:[-•*▪●◦]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)]|\(?[ivxIVX]{1,4}[.)])\s+")


class DocumentParser(ABC):
    """Turns raw bytes into a structure-preserving :class:`ParsedDocument`."""

    extensions: tuple[str, ...] = ()
    mime_types: tuple[str, ...] = ()

    def supports(self, raw: RawDocument) -> bool:
        ext = PurePosixPath(raw.filename.lower()).suffix
        if ext in self.extensions:
            return True
        return bool(raw.mime_type and raw.mime_type.split(";")[0].strip() in self.mime_types)

    @abstractmethod
    def parse(self, raw: RawDocument) -> ParsedDocument: ...


class ParserRegistry:
    """Open/closed: add a format by registering a parser, not by editing the pipeline."""

    def __init__(self, parsers: list[DocumentParser] | None = None) -> None:
        self._parsers: list[DocumentParser] = list(parsers or [])

    def register(self, parser: DocumentParser) -> None:
        self._parsers.append(parser)

    def for_document(self, raw: RawDocument) -> DocumentParser:
        for parser in self._parsers:
            if parser.supports(raw):
                return parser
        raise UnsupportedDocumentError(
            f"No parser for '{raw.filename}' ({raw.mime_type})", details={"uri": raw.source_uri}
        )


def is_list_item(text: str) -> bool:
    return bool(_LIST_MARKER.match(text))


def table_rows_to_text(rows: list[list[str]], *, has_header: bool = True) -> str:
    """Render a table so every row is self-describing ("Header: value; ...").

    Keeping headers with each value means a dosage cell is never separated from the meaning of
    its column (crop, pest, formulation, waiting period) when rows are later split into chunks.
    """
    clean = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows if row]
    clean = [r for r in clean if any(r)]
    if not clean:
        return ""
    if has_header and len(clean) > 1:
        header = clean[0]
        lines = []
        for row in clean[1:]:
            parts = []
            for i, cell in enumerate(row):
                if not cell:
                    continue
                name = header[i] if i < len(header) and header[i] else f"Column {i + 1}"
                parts.append(f"{name}: {cell}")
            if parts:
                lines.append("; ".join(parts))
        return "\n".join(lines)
    return "\n".join(" | ".join(c for c in r if c) for r in clean)


def build_sections(blocks: list[Block], *, title: str | None = None) -> list[Section]:
    """Group a flat block stream into sections keyed by their heading path."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    current = Section(heading_path=[title] if title else [])
    for block in blocks:
        if block.kind == BlockKind.HEADING:
            if current.blocks:
                sections.append(current)
            level = max(block.level, 1)
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, block.text.strip()))
            path = [h for _, h in stack]
            current = Section(heading_path=path)
        else:
            if block.text.strip() or block.rows:
                current.blocks.append(block)
    if current.blocks:
        sections.append(current)
    return sections
