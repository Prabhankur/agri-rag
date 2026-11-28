"""Layout-aware PDF parsing with pdfplumber.

Why pdfplumber: MIT-licensed (PyMuPDF is AGPL), exposes per-character font size/name (needed to
detect headings) and has solid table detection — critical for CIBRC-style dosage tables.
Scanned (image-only) PDFs are rejected with a clear error; OCR is a documented extension point.
"""

from __future__ import annotations

import io
import statistics
from dataclasses import dataclass

import pdfplumber

from app.core.exceptions import DocumentParsingError
from app.domain.enums import BlockKind
from app.domain.models import Block, ParsedDocument, RawDocument
from app.ingestion.cleaners.normalizer import TextNormalizer, find_repeated_lines, is_repeated_line
from app.ingestion.parsers.base import (
    DocumentParser,
    build_sections,
    is_list_item,
    table_rows_to_text,
)


@dataclass(slots=True)
class _Line:
    text: str
    top: float
    bottom: float
    size: float
    bold: bool
    page: int


@dataclass(slots=True)
class _Item:
    top: float
    page: int
    block: Block


class PdfParser(DocumentParser):
    extensions = (".pdf",)
    mime_types = ("application/pdf",)

    def __init__(self, normalizer: TextNormalizer, max_pages: int = 500) -> None:
        self.normalizer = normalizer
        self.max_pages = max_pages

    def parse(self, raw: RawDocument) -> ParsedDocument:
        if not raw.content.startswith(b"%PDF"):
            raise DocumentParsingError("File is not a valid PDF (missing %PDF header)")
        try:
            pdf = pdfplumber.open(io.BytesIO(raw.content))
        except Exception as exc:  # pdfminer raises many exception types
            raise DocumentParsingError(f"Unable to open PDF: {exc}") from exc
        with pdf:
            if len(pdf.pages) > self.max_pages:
                raise DocumentParsingError(
                    f"PDF has {len(pdf.pages)} pages (limit {self.max_pages})"
                )
            page_lines: list[list[_Line]] = []
            page_tables: list[list[_Item]] = []
            for pno, page in enumerate(pdf.pages, start=1):
                lines, tables = self._extract_page(page, pno)
                page_lines.append(lines)
                page_tables.append(tables)
            meta = {k: str(v) for k, v in (pdf.metadata or {}).items() if isinstance(v, str | int)}
            page_count = len(pdf.pages)

        all_lines = [ln for lines in page_lines for ln in lines]
        if not all_lines and not any(page_tables):
            raise DocumentParsingError("PDF has no extractable text layer (scanned image?)")

        repeated = find_repeated_lines([[ln.text for ln in lines] for lines in page_lines])
        body_size = statistics.median([ln.size for ln in all_lines]) if all_lines else 10.0

        items: list[_Item] = []
        for lines, tables in zip(page_lines, page_tables, strict=True):
            kept = [ln for ln in lines if not is_repeated_line(ln.text, repeated)]
            items.extend(self._lines_to_items(kept, body_size))
            items.extend(tables)
        items.sort(key=lambda it: (it.page, it.top))
        blocks = [it.block for it in items]

        title = self._title(meta, blocks)
        return ParsedDocument(
            title=title,
            sections=build_sections(blocks, title=None),
            page_count=page_count,
            metadata={"pdf_metadata": meta},
        )

    def _extract_page(self, page, pno: int) -> tuple[list[_Line], list[_Item]]:  # type: ignore[no-untyped-def]
        tables: list[_Item] = []
        bboxes = []
        try:
            for table in page.find_tables():
                rows = table.extract()
                text = self.normalizer.normalize(table_rows_to_text(rows))
                if text:
                    bboxes.append(table.bbox)
                    tables.append(
                        _Item(
                            top=table.bbox[1],
                            page=pno,
                            block=Block(BlockKind.TABLE, text, page=pno, rows=rows),
                        )
                    )
        except Exception:  # table detection is best-effort; never fail the page on it
            bboxes, tables = [], []

        def outside_tables(obj: dict) -> bool:
            x = (obj["x0"] + obj["x1"]) / 2
            y = (obj["top"] + obj["bottom"]) / 2
            return not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in bboxes)

        words = page.extract_words(extra_attrs=["size", "fontname"], use_text_flow=True)
        words = [w for w in words if outside_tables(w)]
        lines: list[_Line] = []
        for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
            if lines and abs(lines[-1].top - w["top"]) <= 3 and lines[-1].page == pno:
                ln = lines[-1]
                ln.text += " " + w["text"]
                ln.size = max(ln.size, float(w["size"]))
                ln.bottom = max(ln.bottom, w["bottom"])
                ln.bold = ln.bold and "bold" in str(w["fontname"]).lower()
            else:
                lines.append(
                    _Line(
                        text=w["text"],
                        top=w["top"],
                        bottom=w["bottom"],
                        size=float(w["size"]),
                        bold="bold" in str(w["fontname"]).lower(),
                        page=pno,
                    )
                )
        return lines, tables

    def _lines_to_items(self, lines: list[_Line], body_size: float) -> list[_Item]:
        items: list[_Item] = []
        para: list[_Line] = []

        def flush() -> None:
            if para:
                text = self.normalizer.normalize(" ".join(ln.text for ln in para))
                if text:
                    kind = BlockKind.LIST_ITEM if is_list_item(text) else BlockKind.PARAGRAPH
                    items.append(_Item(para[0].top, para[0].page, Block(kind, text, page=para[0].page)))
                para.clear()

        for ln in lines:
            text = ln.text.strip()
            if not text:
                continue
            is_heading = (
                len(text) <= 120
                and not text.endswith((".", ",", ";"))
                and (ln.size >= body_size * 1.15 or (ln.bold and len(text) <= 80))
                and any(ch.isalpha() for ch in text)
            )
            if is_heading:
                flush()
                level = 1 if ln.size >= body_size * 1.5 else 2 if ln.size >= body_size * 1.15 else 3
                items.append(
                    _Item(ln.top, ln.page, Block(BlockKind.HEADING, self.normalizer.normalize(text), page=ln.page, level=level))
                )
                continue
            if para:
                prev = para[-1]
                gap = ln.top - prev.bottom
                if gap > max(prev.bottom - prev.top, 1) * 0.9 or is_list_item(text):
                    flush()
            para.append(ln)
        flush()
        return items

    @staticmethod
    def _title(meta: dict[str, str], blocks: list[Block]) -> str | None:
        t = (meta.get("Title") or "").strip()
        if t and len(t) > 3 and not t.lower().startswith(("microsoft", "untitled")):
            return t
        for b in blocks[:15]:
            if b.kind == BlockKind.HEADING and len(b.text) > 3:
                return b.text
        return None
