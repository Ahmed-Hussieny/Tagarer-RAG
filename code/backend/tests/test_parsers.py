"""Tests for document parsers."""

import tempfile
from pathlib import Path

import pytest

from app.core.document_parser import (
    parse_document,
    parse_docx,
    parse_from_bytes,
    parse_pdf,
    parse_txt,
    parse_xlsx,
)


class TestTxtParser:
    def test_windows_1256_arabic_is_decoded_not_mojibake(self):
        arabic = "مرحبا بالعالم"
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        tmp.write_bytes(arabic.encode("cp1256"))
        try:
            assert parse_txt(tmp).text == arabic
        finally:
            tmp.unlink()

    def test_utf8_bom_is_stripped(self):
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        tmp.write_bytes("\ufeffhello".encode("utf-8"))
        try:
            assert parse_txt(tmp).text == "hello"
        finally:
            tmp.unlink()

    def test_basic_text(self):
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        tmp.write_text("Hello world.", encoding="utf-8")
        result = parse_txt(tmp)
        assert result.text == "Hello world."
        assert result.file_type == "txt"
        assert result.metadata["line_count"] == 1
        tmp.unlink()

    def test_multiline(self):
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        tmp.write_text("Line1\nLine2\nLine3", encoding="utf-8")
        result = parse_txt(tmp)
        assert result.text == "Line1\nLine2\nLine3"
        assert result.metadata["line_count"] == 3
        tmp.unlink()

    def test_unicode(self):
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        text = "French: Bonjour\nArabic: \u0645\u0631\u062d\u0628\u0627"
        tmp.write_text(text, encoding="utf-8")
        result = parse_txt(tmp)
        assert "Bonjour" in result.text
        tmp.unlink()


class TestPdfParser:
    def test_basic_pdf(self):
        from reportlab.pdfgen import canvas

        tmp = Path(tempfile.mktemp(suffix=".pdf"))
        c = canvas.Canvas(str(tmp))
        c.setTitle("TestPDF")
        c.setAuthor("Tester")
        c.drawString(100, 750, "PDF text content.")
        c.save()
        result = parse_pdf(tmp)
        assert "PDF text content." in result.text
        assert result.metadata["page_count"] == 1
        assert result.metadata["title"] == "TestPDF"
        assert result.metadata["author"] == "Tester"
        tmp.unlink()

    def test_multi_page(self):
        from reportlab.pdfgen import canvas

        tmp = Path(tempfile.mktemp(suffix=".pdf"))
        c = canvas.Canvas(str(tmp))
        for i in range(1, 4):
            c.drawString(100, 750, f"Page {i}")
            c.showPage()
        c.save()
        result = parse_pdf(tmp)
        assert result.metadata["page_count"] == 3
        assert len(result.pages) == 3
        tmp.unlink()


class TestDocxParser:
    def test_basic_docx(self):
        from docx import Document

        tmp = Path(tempfile.mktemp(suffix=".docx"))
        doc = Document()
        doc.add_paragraph("Hello from DOCX.")
        doc.core_properties.title = "DocxTest"
        doc.save(str(tmp))
        result = parse_docx(tmp)
        assert "Hello from DOCX." in result.text
        assert result.metadata["title"] == "DocxTest"
        assert result.metadata["paragraph_count"] >= 1
        tmp.unlink()


class TestXlsxParser:
    def test_basic_xlsx(self):
        from openpyxl import Workbook

        tmp = Path(tempfile.mktemp(suffix=".xlsx"))
        wb = Workbook()
        ws = wb.active
        ws["A1"] = "Col1"
        ws["B1"] = "Col2"
        ws["A2"] = "Data1"
        ws["B2"] = "Data2"
        wb.save(str(tmp))
        result = parse_xlsx(tmp)
        assert "Col1" in result.text
        assert "Data1" in result.text
        assert len(result.tables) >= 1
        tmp.unlink()


class TestDispatcher:
    def test_auto_detect(self):
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        tmp.write_text("Auto detect test.", encoding="utf-8")
        result = parse_document(str(tmp))
        assert result.file_type == "txt"
        tmp.unlink()

    def test_override_type(self):
        tmp = Path(tempfile.mktemp(suffix=".txt"))
        tmp.write_text("Override test.", encoding="utf-8")
        result = parse_document(str(tmp), file_type="txt")
        assert result.file_type == "txt"
        assert "Override" in result.text
        tmp.unlink()

    def test_unsupported_type(self):
        tmp = Path(tempfile.mktemp(suffix=".xyz"))
        tmp.write_text("Bad ext.", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported"):
            parse_document(str(tmp))
        tmp.unlink()

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            parse_document("/nonexistent/file.pdf")


class TestParseFromBytes:
    def test_txt_bytes(self):
        data = b"Hello from bytes."
        result = parse_from_bytes(data, "test.txt")
        assert result.text == "Hello from bytes."
        assert result.file_type == "txt"

    def test_pdf_bytes(self):
        import io

        from reportlab.pdfgen import canvas

        buf = io.BytesIO()
        c = canvas.Canvas(buf)
        c.drawString(100, 750, "Bytes PDF.")
        c.save()
        data = buf.getvalue()
        result = parse_from_bytes(data, "test.pdf")
        assert "Bytes PDF." in result.text
        assert result.file_type == "pdf"
