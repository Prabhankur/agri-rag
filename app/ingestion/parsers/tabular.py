"""CSV / XLSX parsing for structured sources (e.g. CIBRC registration and label-claim tables).

Each data row becomes one TABLE block whose text renders every cell with its column header,
so a row is a self-contained record: pesticide + crop + pest + dose + waiting period together.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable

from openpyxl import load_workbook

from app.core.exceptions import DocumentParsingError
from app.domain.enums import BlockKind
from app.domain.models import Block, ParsedDocument, RawDocument, Section
from app.ingestion.cleaners.normalizer import TextNormalizer
from app.ingestion.parsers.base import DocumentParser, table_rows_to_text

HeaderMapper = Callable[[list[str]], list[str]]


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise DocumentParsingError("Unable to decode CSV text")


class TabularParser(DocumentParser):
    extensions = (".csv", ".xlsx")
    mime_types = (
        "text/csv",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    def __init__(
        self,
        normalizer: TextNormalizer,
        header_mapper: HeaderMapper | None = None,
        max_rows: int = 200_000,
    ) -> None:
        self.normalizer = normalizer
        self.header_mapper = header_mapper
        self.max_rows = max_rows

    def parse(self, raw: RawDocument) -> ParsedDocument:
        name = raw.filename.lower()
        if name.endswith(".xlsx"):
            sheets = self._read_xlsx(raw.content)
        else:
            sheets = {"data": self._read_csv(raw.content)}
        sections: list[Section] = []
        for sheet_name, rows in sheets.items():
            rows = [r for r in rows if any((c or "").strip() for c in r)]
            if len(rows) < 2:
                continue
            header = [self.normalizer.normalize(h or "") for h in rows[0]]
            if self.header_mapper:
                header = self.header_mapper(header)
            blocks = []
            for row in rows[1 : self.max_rows + 1]:
                text = self.normalizer.normalize(table_rows_to_text([header, row]))
                if text:
                    blocks.append(Block(BlockKind.TABLE, text, rows=[header, row]))
            if blocks:
                sections.append(Section(heading_path=[sheet_name], blocks=blocks))
        if not sections:
            raise DocumentParsingError("Tabular file contains no data rows")
        title = raw.hints.get("title") or raw.filename.rsplit(".", 1)[0].replace("_", " ")
        return ParsedDocument(title=title, sections=sections, metadata={"tabular": True})

    def _read_csv(self, data: bytes) -> list[list[str]]:
        text = _decode(data)
        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel
        return [list(r) for r in csv.reader(io.StringIO(text), dialect)]

    def _read_xlsx(self, data: bytes) -> dict[str, list[list[str]]]:
        if not data.startswith(b"PK"):
            raise DocumentParsingError("Not a valid XLSX (zip) file")
        try:
            wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        except Exception as exc:
            raise DocumentParsingError(f"Unable to open workbook: {exc}") from exc
        out: dict[str, list[list[str]]] = {}
        try:
            for ws in wb.worksheets:
                rows: list[list[str]] = []
                for i, row in enumerate(ws.iter_rows(values_only=True)):
                    if i > self.max_rows:
                        break
                    rows.append(["" if v is None else str(v) for v in row])
                out[ws.title] = rows
        finally:
            wb.close()
        return out
