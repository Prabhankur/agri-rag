from __future__ import annotations

from datetime import date

import pytest

from app.core.config import IngestionSettings
from app.core.exceptions import (
    DocumentParsingError,
    UnsupportedDocumentError,
    ValidationFailedError,
)
from app.domain.enums import BlockKind, DocumentType, SourceType
from app.domain.models import Block, ParsedDocument, RawDocument, Section
from app.ingestion.cleaners.dedup import (
    find_near_duplicate,
    from_signed64,
    hamming,
    simhash64,
    text_fingerprint,
    to_signed64,
)
from app.ingestion.cleaners.normalizer import TextNormalizer, digits_to_ascii, find_repeated_lines
from app.ingestion.cleaners.quality import DocumentQualityChecker
from app.ingestion.enrichment.classifier import (
    RuleBasedDocumentClassifier,
    detect_language,
    extract_publication_date,
    parse_date_hint,
)
from app.ingestion.parsers.html import HtmlParser
from app.ingestion.parsers.pdf import PdfParser
from app.ingestion.parsers.tabular import TabularParser
from app.ingestion.parsers.text import PlainTextParser
from app.ingestion.sources import CibrcProfile
from app.ingestion.validation import safe_filename, validate_file
from tests.fixtures.synthetic import ADVISORY_HTML, ADVISORY_MD, REGISTRATION_CSV, make_pdf_bytes

N = TextNormalizer()


def raw(name: str, content: bytes | str, st: SourceType = SourceType.ICAR) -> RawDocument:
    data = content.encode() if isinstance(content, str) else content
    return RawDocument(source_type=st, source_uri=f"file://{name}", content=data, filename=name)


# ------------------------------------------------------------------ lexicon
class TestLexicon:
    def test_english_hindi_romanised_and_acronyms(self, lexicon):
        e = lexicon.extract("Dhan me BPH aur तना छेदक, UP me kharif. Use DAP. गेहूं में पीला रतुआ")
        assert {"rice", "wheat"} <= e.crops
        assert {"brown planthopper", "stem borer"} <= e.pests
        assert "yellow rust" in e.diseases
        assert "uttar pradesh" in e.locations
        assert "kharif" in e.seasons
        assert "diammonium phosphate" in e.fertilizers

    def test_longest_match_and_word_boundaries(self, lexicon):
        e = lexicon.extract("green gram and black gram; the word 'up' in lowercase is not a state")
        assert e.crops == {"green gram", "black gram"}
        assert not e.locations

    def test_scientific_names_and_hyphen_variants(self, lexicon):
        e = lexicon.extract("Spodoptera frugiperda damage; lambda cyhalothrin and lambda-cyhalothrin")
        assert "fall armyworm" in e.pests
        assert e.pesticides == {"lambda-cyhalothrin"}

    def test_canonicalize_and_expansion(self, lexicon):
        assert lexicon.canonicalize("crops", "Paddy") == "rice"
        assert lexicon.canonicalize("crops", "unknown-crop") is None
        terms = lexicon.expansion_terms(lexicon.extract("gehun"))
        assert "wheat" in terms and "गेहूं" in terms


# ------------------------------------------------------------------ cleaners
class TestCleaners:
    def test_normalizer_fixes_artefacts_but_keeps_numbers(self):
        out = N.normalize("ﬁeld  manage-\nment\u00ad of 2.5 ml/l\r\n\n\n\nnext")
        assert out == "field management of 2.5 ml/l\n\nnext"

    def test_devanagari_digits(self):
        assert digits_to_ascii("१.५ मि.ली.") == "1.5 मि.ली."

    def test_repeated_header_footer_detection(self):
        pages = [["ICAR Bulletin", f"body {i}", f"Page {i}"] for i in range(5)]
        rep = find_repeated_lines(pages)
        assert "icar bulletin" in rep and "page #" in rep

    def test_simhash_near_duplicate(self):
        a = " ".join(f"advisory sentence {i} mentions field {i * 7} and practice {i % 13}" for i in range(150))
        b = a.replace("field 70 ", "plot 70 ", 1)  # one small edit, e.g. a republished advisory
        c = " ".join(f"unrelated text {i} about storage bins {i * 3} and grain {i % 5}" for i in range(150))
        ha, hb, hc = simhash64(a), simhash64(b), simhash64(c)
        assert hamming(ha, hb) < hamming(ha, hc)
        assert from_signed64(to_signed64(ha)) == ha
        assert find_near_duplicate(to_signed64(hb), [(1, to_signed64(ha)), (2, to_signed64(hc))], 6) == 1
        assert text_fingerprint("A  b, c") == text_fingerprint("a b c")

    def test_quality_gate(self):
        q = DocumentQualityChecker(IngestionSettings(min_text_chars=50))
        good = ParsedDocument("t", [Section(["h"], [Block(BlockKind.PARAGRAPH, "valid text " * 20)])])
        assert q.check(good).passed
        short = ParsedDocument("t", [Section(["h"], [Block(BlockKind.PARAGRAPH, "tiny")])])
        assert not q.check(short).passed
        legacy = ParsedDocument("t", [Section(["h"], [Block(BlockKind.PARAGRAPH, "¼ÆÁ¢ ¾ÌÉ¡ " * 40)])])
        report = q.check(legacy)
        assert not report.passed


# ------------------------------------------------------------------ classification
class TestClassification:
    def test_doc_types(self):
        clf = RuleBasedDocumentClassifier()
        assert clf.classify("Registration No. 123 under the Insecticides Act, label claim", SourceType.OTHER) == DocumentType.PESTICIDE_REGISTRATION
        assert clf.classify("Abstract. Materials and methods. Results and discussion. References", SourceType.ICAR) == DocumentType.RESEARCH_PUBLICATION
        assert clf.classify("Agromet advisory: rainfall forecast for this week", SourceType.KVK) == DocumentType.SEASONAL_ADVISORY
        assert clf.classify("hello", SourceType.OTHER) == DocumentType.GENERAL
        assert clf.classify("x", SourceType.OTHER, hint="variety_information") == DocumentType.VARIETY_INFORMATION

    def test_language(self):
        assert detect_language("धान की खेती में खाद") == "hi"
        assert detect_language("rice cultivation practices") == "en"

    def test_publication_date_is_conservative(self):
        assert extract_publication_date("Published: March 2021\nbody") == date(2021, 3, 1)
        assert extract_publication_date("© 2019 ICAR") == date(2019, 1, 1)
        assert extract_publication_date("In 1998 a drought affected yields") is None
        assert parse_date_hint("2020-07") == date(2020, 7, 1)
        assert parse_date_hint("bad") is None


# ------------------------------------------------------------------ parsers
class TestParsers:
    def test_markdown(self):
        doc = PlainTextParser(N).parse(raw("a.md", ADVISORY_MD))
        assert doc.title.startswith("Rice crop advisory")
        headings = [s.heading_path[-1] for s in doc.sections]
        assert "Stem borer management" in headings
        sb = next(s for s in doc.sections if s.heading_path[-1] == "Stem borer management")
        assert any(b.kind == BlockKind.LIST_ITEM for b in sb.blocks)

    def test_html_removes_boilerplate_and_keeps_tables(self):
        doc = HtmlParser(N).parse(raw("a.html", ADVISORY_HTML))
        assert "Wheat rabi advisory" in doc.title
        assert "Home | About" not in doc.full_text and "Copyright footer" not in doc.full_text
        assert "Stage: Crown root initiation; Days after sowing: 20-25" in doc.full_text
        assert doc.sections[0].heading_path[0].startswith("Wheat rabi advisory")

    def test_csv_rows_are_self_describing_with_cibrc_header_mapping(self):
        parser = TabularParser(N, header_mapper=CibrcProfile().header_mapper())
        doc = parser.parse(raw("reg.csv", REGISTRATION_CSV, SourceType.CIBRC))
        rows = [b.text for s in doc.sections for b in s.blocks]
        assert len(rows) == 3
        assert rows[0].startswith("Pesticide: Examplocide 20% SC; Crop: Rice; Target pest/disease: Yellow stem borer")
        assert "Dosage/ha a.i. (g): 30" in rows[0]  # unit-bearing header kept verbatim
        assert "Waiting period (days): 21" in rows[0]

    def test_pdf_layout_headings_and_tables(self):
        pdf = make_pdf_bytes()
        doc = PdfParser(N).parse(raw("g.pdf", pdf))
        assert doc.page_count == 1
        assert any("Fall armyworm" in " ".join(s.heading_path) for s in doc.sections)
        assert "Product: Examplocide 20% SC; Dose: 0.4 ml per litre of water" in doc.full_text

    def test_pdf_rejects_non_pdf(self):
        with pytest.raises(DocumentParsingError):
            PdfParser(N).parse(raw("x.pdf", b"not a pdf"))


# ------------------------------------------------------------------ validation
class TestFileValidation:
    def test_magic_bytes_and_extensions(self):
        exts = [".pdf", ".csv", ".html"]
        assert validate_file("a.pdf", b"%PDF-1.7 ...", allowed_extensions=exts, max_bytes=100) == ".pdf"
        with pytest.raises(UnsupportedDocumentError):
            validate_file("a.pdf", b"MZ\x90\x00", allowed_extensions=exts, max_bytes=100)
        with pytest.raises(UnsupportedDocumentError):
            validate_file("a.exe", b"x", allowed_extensions=exts, max_bytes=100)
        with pytest.raises(ValidationFailedError):
            validate_file("a.csv", b"x" * 200, allowed_extensions=exts, max_bytes=100)
        with pytest.raises(UnsupportedDocumentError):
            validate_file("a.csv", b"a,b\x00c", allowed_extensions=exts, max_bytes=100)

    def test_safe_filename_strips_paths(self):
        assert safe_filename("../../etc/passwd") == "passwd"
        assert safe_filename("C:\\x\\my file;rm.pdf") == "my file_rm.pdf"
