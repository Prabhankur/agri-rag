from __future__ import annotations

import re

from app.core.exceptions import DocumentParsingError
from app.domain.enums import BlockKind
from app.domain.models import Block, ParsedDocument, RawDocument
from app.ingestion.cleaners.normalizer import TextNormalizer
from app.ingestion.parsers.base import DocumentParser, build_sections, is_list_item

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


class PlainTextParser(DocumentParser):
    """Plain text and Markdown (``#`` headings, blank-line separated paragraphs)."""

    extensions = (".txt", ".md")
    mime_types = ("text/plain", "text/markdown")

    def __init__(self, normalizer: TextNormalizer) -> None:
        self.normalizer = normalizer

    def parse(self, raw: RawDocument) -> ParsedDocument:
        try:
            text = raw.content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParsingError("Text files must be UTF-8") from exc
        blocks: list[Block] = []
        for para in re.split(r"\n\s*\n", text):
            lines = [ln for ln in para.strip().split("\n") if ln.strip()]
            buf: list[str] = []
            for line in lines:
                m = _MD_HEADING.match(line.strip())
                if m:
                    if buf:
                        blocks.append(self._para(buf))
                        buf = []
                    blocks.append(
                        Block(BlockKind.HEADING, self.normalizer.normalize(m.group(2)), level=len(m.group(1)))
                    )
                elif is_list_item(line):
                    if buf:
                        blocks.append(self._para(buf))
                        buf = []
                    blocks.append(Block(BlockKind.LIST_ITEM, self.normalizer.normalize(line)))
                else:
                    buf.append(line)
            if buf:
                blocks.append(self._para(buf))
        title = next((b.text for b in blocks if b.kind == BlockKind.HEADING), raw.hints.get("title"))
        return ParsedDocument(title=title, sections=build_sections(blocks))

    def _para(self, lines: list[str]) -> Block:
        return Block(BlockKind.PARAGRAPH, self.normalizer.normalize(" ".join(lines)))
