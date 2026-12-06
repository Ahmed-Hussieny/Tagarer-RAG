"""Document parser: PDF, DOCX, XLSX, TXT -> text + metadata.

Uses pypdf (primary) + pdfplumber (tables) for PDF, python-docx for DOCX,
openpyxl for XLSX. Pure Python stack -- no native deps.
"""

from __future__ import annotations

import logging
import os
from typing import Any
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ParseResult:
    """Structured output from document parsing."""

    text: str = ""
    metadata: dict = field(default_factory=dict)
    file_type: str = ""
    pages: list[str] = field(default_factory=list)
    tables: list[list[list[str]]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def parse_pdf(path: Path) -> ParseResult:
    """Extract text from PDF using pypdf + pdfplumber for tables."""
    import pypdf

    result = ParseResult(file_type="pdf")
    reader = pypdf.PdfReader(str(path))
    meta: Any = reader.metadata or {}

    result.metadata = {
        "title": (meta.get("/Title") or "") or "",
        "author": (meta.get("/Author") or "") or "",
        "subject": (meta.get("/Subject") or "") or "",
        "creator": (meta.get("/Creator") or "") or "",
        "producer": (meta.get("/Producer") or "") or "",
        "page_count": len(reader.pages),
        "file_size": path.stat().st_size,
    }

    for page in reader.pages:
        text = page.extract_text() or ""
        result.pages.append(text)
        result.text += text + "\n\n"

    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            for tbl_page in pdf.pages:
                tbls = tbl_page.extract_tables()
                for tbl in tbls:
                    cleaned: list[list[str]] = []
                    for row in tbl:
                        cleaned.append([(c or "").strip() for c in row])
                    result.tables.append(cleaned)
    except Exception as exc:
        logger.debug("pdfplumber table extraction skipped: %s", exc)

    return result


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------


def parse_docx(path: Path) -> ParseResult:
    """Extract text from DOCX using python-docx."""
    import docx

    result = ParseResult(file_type="docx")
    doc = docx.Document(str(path))

    core = doc.core_properties
    result.metadata = {
        "title": core.title or "",
        "author": core.author or "",
        "created": str(core.created) if core.created else "",
        "modified": str(core.modified) if core.modified else "",
        "page_count": 0,
        "file_size": path.stat().st_size,
        "paragraph_count": len(doc.paragraphs),
    }

    paragraphs: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)
    result.text = "\n\n".join(paragraphs)

    for tbl in doc.tables:
        table_data: list[list[str]] = []
        for row in tbl.rows:
            table_data.append([cell.text.strip() for cell in row.cells])
        result.tables.append(table_data)

    return result


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------


def parse_xlsx(path: Path) -> ParseResult:
    """Extract text from XLSX using openpyxl."""
    import openpyxl

    result = ParseResult(file_type="xlsx")
    wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)

    result.metadata = {
        "title": path.stem,
        "author": wb.properties.creator or "",
        "created": str(wb.properties.created) if wb.properties.created else "",
        "modified": str(wb.properties.modified) if wb.properties.modified else "",
        "file_size": path.stat().st_size,
        "sheet_count": len(wb.sheetnames),
        "sheets": wb.sheetnames,
    }

    text_parts: list[str] = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        sheet_text: list[str] = []
        sheet_table: list[list[str]] = []
        for row in ws.iter_rows(values_only=True):
            row_str = " | ".join(str(c) for c in row if c is not None)
            if row_str.strip():
                sheet_text.append(row_str)
                sheet_table.append([str(c) if c is not None else "" for c in row])
        if sheet_text:
            text_parts.append(f"--- Sheet: {sheet_name} ---\n" + "\n".join(sheet_text))
        if sheet_table:
            result.tables.append(sheet_table)

    result.text = "\n\n".join(text_parts)
    wb.close()
    return result


# ---------------------------------------------------------------------------
# TXT
# ---------------------------------------------------------------------------


def decode_text(data: bytes) -> str:
    """Decode plain text: UTF-8 (BOM stripped), falling back to Windows-1256 (Arabic)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1256", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")  # universal newlines, as read_text did


def parse_txt(path: Path) -> ParseResult:
    """Read plain text file."""
    result = ParseResult(file_type="txt")
    result.text = decode_text(path.read_bytes())
    result.metadata = {
        "title": path.stem,
        "file_size": path.stat().st_size,
        "line_count": result.text.count("\n") + 1,
    }
    return result


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

SUPPORTED_TYPES = {"pdf", "docx", "xlsx", "txt"}


def parse_document(path: str | Path, file_type: str | None = None) -> ParseResult:
    """Detect type and dispatch to correct parser."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if file_type is None:
        file_type = path.suffix.lstrip(".").lower()

    file_type = file_type.lower()

    parsers = {
        "pdf": parse_pdf,
        "docx": parse_docx,
        "xlsx": parse_xlsx,
        "txt": parse_txt,
    }
    parser = parsers.get(file_type)
    if parser is None:
        raise ValueError(f'Unsupported file type: "{file_type}". Supported: {", ".join(sorted(SUPPORTED_TYPES))}')
    return parser(path)


# ---------------------------------------------------------------------------
# Utility: parse from bytes (for Celery tasks)
# ---------------------------------------------------------------------------


def parse_from_bytes(data: bytes, filename: str) -> ParseResult:
    """Write bytes to temp file, parse, return result."""
    ext = Path(filename).suffix or ".tmp"
    import tempfile as _tfmod

    tmp = _tfmod.NamedTemporaryFile(suffix=ext, delete=False)
    try:
        tmp_path = tmp.name
        tmp.write(data)
        tmp.close()
        return parse_document(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
