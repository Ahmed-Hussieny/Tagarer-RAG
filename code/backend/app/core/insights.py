"""Insight generator.

Numeric extraction reuses the entity extractors (money, percent, numbers) to build
a structured statistics list per document. Chart specifications are emitted as
Plotly JSON for the client to render; no server-side chart rendering is done.
Exports: CSV from the standard library, Excel via openpyxl.
"""

from __future__ import annotations

import csv
import io
import logging

from app.core.entities import ENTITY_PATTERNS

logger = logging.getLogger(__name__)

MAX_INSIGHT_VALUES = 50
_FORMULA_PREFIXES = ("=", "+", "-", "@", chr(9), chr(13))


def _safe_cell(value):
    """Neutralise spreadsheet formula injection by quoting leading-sigil cells."""
    if isinstance(value, str) and value.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def extract_numeric_stats(text: str) -> dict:
    """Extract structured numeric stats from document text.

    Returns {"money": [...], "percent": [...], "numbers": [...], "count": n}
    """
    text = text or ""
    money = [m.group() for m in ENTITY_PATTERNS["money"].finditer(text)][:MAX_INSIGHT_VALUES]
    percents = [m.group() for m in ENTITY_PATTERNS["percent"].finditer(text)][:MAX_INSIGHT_VALUES]
    numbers = [m.group() for m in ENTITY_PATTERNS["number"].finditer(text)][:MAX_INSIGHT_VALUES]
    return {
        "money": money,
        "percent": percents,
        "numbers": numbers,
        "count": len(money) + len(percents) + len(numbers),
    }


def _to_float(value: str):
    """Best-effort parse of an extracted numeric string -> float or None."""
    try:
        return float(value.replace(",", "").replace("$", "").replace("%", "").rstrip("USD EUR dollars euros").strip())
    except (ValueError, AttributeError):
        return None


def build_chart_spec(stat_text: str, chart_type: str = "bar") -> dict:
    """Build a Plotly JSON spec for the document's numeric values.

    Laziest useful chart: bar chart of extracted percentages (or money).
    Falls back to a pie of entity types when no numeric series exists.
    """
    stats = extract_numeric_stats(stat_text)
    values = [_to_float(v) for v in (stats["percent"] or stats["money"])]
    values = [v for v in values if v is not None][:20]

    if len(values) >= 2:
        labels = [f"Value {i + 1}" for i in range(len(values))]
        data = [
            {
                "type": chart_type,
                "x": labels,
                "y": values,
                "name": "extracted values",
            }
        ]
        layout = {"title": "Extracted numeric values", "height": 300}
    else:
        # Fall back to entity-type distribution
        labels = [k for k, v in stats.items() if k != "count" and v]
        data = [
            {
                "type": "pie",
                "labels": labels,
                "values": [len(stats[k]) for k in labels],
                "name": "entity types",
            }
        ]
        layout = {"title": "Extracted entity distribution", "height": 300}

    return {"data": data, "layout": layout, "source": "extracted"}


def export_csv(rows: list[dict], columns: list[str]) -> str:
    """Render rows to CSV text."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _safe_cell(v) for k, v in row.items()})
    return buf.getvalue()


def export_xlsx(rows: list[dict], sheet_name: str = "insights") -> bytes:
    """Render rows to an Excel workbook (openpyxl)."""
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]
    if rows:
        headers = list(rows[0].keys())
        ws.append(headers)
        for row in rows:
            ws.append([_safe_cell(row.get(h, "")) for h in headers])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
