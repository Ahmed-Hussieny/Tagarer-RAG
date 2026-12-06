"""Entity extraction.

Regex-based extraction of dates, emails, URLs, money, percentages and numbers,
using the standard library and no model downloads. A learned NER model would be
considered only if entity quality is measured as insufficient.
"""

from __future__ import annotations

import re

ENTITY_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "url": re.compile(r"https?://[^\s]+|www\.[^\s]+"),
    "date": re.compile(
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        r"|\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b"
        r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b"
    ),
    "money": re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*\s?(?:USD|EUR|dollars|euros)\b"),
    "percent": re.compile(r"\d+(?:\.\d+)?\s?%"),
    "number": re.compile(r"\b\d[\d,]{2,}\b"),  # 3+ digit numbers only (avoid noise)
}


def extract_entities(text: str) -> list[dict]:
    """Extract named entities as [{"type": ..., "value": ...}] deduped, capped at 20."""
    found = []
    seen = set()
    for etype, pattern in ENTITY_PATTERNS.items():
        for match in pattern.finditer(text or ""):
            value = match.group().strip()
            key = (etype, value.lower())
            if key in seen:
                continue
            seen.add(key)
            found.append({"type": etype, "value": value[:200]})
            if len(found) >= 20:
                return found
    return found


def extract_entity_set(text: str) -> list[str]:
    """Entity values only (for Qdrant payload filtering)."""
    return [e["value"] for e in extract_entities(text)]
