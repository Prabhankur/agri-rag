from __future__ import annotations

from bs4 import BeautifulSoup

from app.core.exceptions import DocumentParsingError
from app.domain.enums import BlockKind
from app.domain.models import Block, ParsedDocument, RawDocument
from app.ingestion.cleaners.normalizer import TextNormalizer
from app.ingestion.parsers.base import DocumentParser, build_sections, table_rows_to_text

_STRIP = ["script", "style", "noscript", "iframe", "nav", "footer", "header", "aside", "form", "svg", "button"]
_BLOCK_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table", "pre", "blockquote", "dd", "dt"]
_DATE_META = ["article:published_time", "dc.date", "dcterms.date", "date", "publication_date", "dc.date.issued"]


class HtmlParser(DocumentParser):
    extensions = (".html", ".htm")
    mime_types = ("text/html", "application/xhtml+xml")

    def __init__(self, normalizer: TextNormalizer) -> None:
        self.normalizer = normalizer

    def parse(self, raw: RawDocument) -> ParsedDocument:
        try:
            soup = BeautifulSoup(raw.content, "lxml")
        except Exception as exc:
            raise DocumentParsingError(f"Invalid HTML: {exc}") from exc

        meta: dict[str, str] = {}
        for m in soup.find_all("meta"):
            key = (m.get("name") or m.get("property") or "").lower()
            if key and m.get("content"):
                meta[key] = str(m["content"])[:500]
        title_tag = soup.find("title")
        page_title = self.normalizer.normalize(title_tag.get_text(" ")) if title_tag else None

        for tag in soup(_STRIP):
            tag.decompose()
        root = soup.find("main") or soup.find("article") or soup.body or soup
        blocks: list[Block] = []
        for el in root.find_all(_BLOCK_TAGS):
            # Skip elements nested inside another captured block (avoid duplicate text).
            if el.find_parent("table") is not None:
                continue
            if el.name != "table" and el.find_parent(["li", "p", "pre", "blockquote"]) is not None:
                continue
            if el.name == "table":
                rows = [
                    [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                    for tr in el.find_all("tr")
                ]
                text = self.normalizer.normalize(table_rows_to_text(rows))
                if text:
                    blocks.append(Block(BlockKind.TABLE, text, rows=rows))
                continue
            text = self.normalizer.normalize(el.get_text(" ", strip=True))
            if not text:
                continue
            if el.name and el.name[0] == "h" and el.name[1:].isdigit():
                blocks.append(Block(BlockKind.HEADING, text, level=int(el.name[1:])))
            elif el.name == "li":
                blocks.append(Block(BlockKind.LIST_ITEM, text))
            else:
                blocks.append(Block(BlockKind.PARAGRAPH, text))

        h1 = next((b.text for b in blocks if b.kind == BlockKind.HEADING and b.level == 1), None)
        published = next((meta[k] for k in _DATE_META if k in meta), None)
        return ParsedDocument(
            title=h1 or page_title,
            sections=build_sections(blocks),
            metadata={"html_meta": meta, "published_meta": published},
        )
