"""Answer grading helpers shared by run_scenario.py and check_ground_truth.py.

Matching is numeral-normalised so "1,285", "1285", "١٬٢٨٥" and "1285.0" all match,
Arabic decimal separators (٫) and "0.40" vs "0.4" match, and ISO dates match
"28 February 2027" / "28/02/2027" forms. Non-numeric facts (e.g. "RLY-740",
"02:10", "Hijaz") match as normalised substrings.
"""

from __future__ import annotations

import re

_ARABIC_TRANS = str.maketrans(
    {
        "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
        "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
        "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4",
        "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
        "٫": ".",  # Arabic decimal separator
        "٬": ",",  # Arabic thousands separator
    }
)
_DIACRITICS = re.compile("[ـً-ٰٟ]")  # tatweel + tashkeel
_NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?")
_NUMERIC_FACT = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?%?")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTHS = {
    m: i for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june", "july", "august",
         "september", "october", "november", "december"], start=1)
}
_DATE_DMY = re.compile(r"\b(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})\b")
_DATE_MDY = re.compile(r"\b([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\b")
_DATE_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")

ABSTAIN_MARKERS = [
    # English
    "not found", "no information", "not mentioned", "does not contain", "do not contain",
    "doesn't contain", "cannot find", "can't find", "could not find", "not in the",
    "not available", "no record", "unable to find", "don't have", "do not have",
    "not provided", "not included", "no data", "not stated", "not specified",
    # Arabic
    "لا يوجد", "لم أجد", "لم اجد", "غير موجود", "غير متوفر", "غير متوفرة", "لا تتوفر",
    "لا تتوفر", "لم يرد", "لا تحتوي", "لا تحتوي", "لا أستطيع", "لا استطيع", "لا توجد",
    "لا يمكنني", "لا يمكن", "غير مذكور", "غير مذكورة", "لم يتم ذكر",
]


def normalise(text: str) -> str:
    """Lower-case, ASCII digits, no diacritics, unified alef/ya/ta-marbuta, single spaces."""
    t = (text or "").translate(_ARABIC_TRANS)
    t = _DIACRITICS.sub("", t).lower()
    t = re.sub("[أإآ]", "ا", t).replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", t).strip()


def canon_number(token: str) -> str:
    """'1,285' -> '1285', '0.40' -> '0.4', '1118.40' -> '1118.4'."""
    value = float(token.replace(",", ""))
    if value == int(value):
        return str(int(value))
    return ("%.6f" % value).rstrip("0").rstrip(".")


def numbers_in(text: str) -> set[str]:
    return {canon_number(m.group(0)) for m in _NUM.finditer(normalise(text))}


def _iso(year: str, month: int, day: str) -> str:
    return f"{int(year):04d}-{month:02d}-{int(day):02d}"


def dates_in(text: str) -> set[str]:
    t = normalise(text)
    found: set[str] = set()
    for m in _DATE_ISO.finditer(t):
        found.add(_iso(m.group(1), int(m.group(2)), m.group(3)))
    for m in _DATE_DMY.finditer(t):
        if m.group(2) in _MONTHS:
            found.add(_iso(m.group(3), _MONTHS[m.group(2)], m.group(1)))
    for m in _DATE_MDY.finditer(t):
        if m.group(1) in _MONTHS:
            found.add(_iso(m.group(3), _MONTHS[m.group(1)], m.group(2)))
    for m in _DATE_SLASH.finditer(t):
        found.add(_iso(m.group(3), int(m.group(2)), m.group(1)))
    return found


def fact_found(fact: str, answer: str) -> bool:
    fact = fact.strip()
    if _ISO.match(fact):
        return fact in dates_in(answer)
    if _NUMERIC_FACT.fullmatch(fact):
        return canon_number(fact.rstrip("%")) in numbers_in(answer)
    return normalise(fact) in normalise(answer)


def abstained(answer: str) -> bool:
    t = normalise(answer)
    return any(normalise(marker) in t for marker in ABSTAIN_MARKERS)


def grade(question: dict, answer: str, sources_blob: str) -> dict:
    """Grade one answer. sources_blob is the JSON text of the API's sources list (or search doc names)."""
    facts = question.get("expected_facts", [])
    hits = [f for f in facts if fact_found(f, answer)]
    recall = (len(hits) / len(facts)) if facts else None
    expected_sources = question.get("expected_sources", [])
    cited = any(s in sources_blob for s in expected_sources) if expected_sources else None
    did_abstain = abstained(answer)
    if question.get("abstain"):
        correct = did_abstain
    else:
        correct = (recall == 1.0) and (cited is None or cited)
    return {
        "fact_recall": recall,
        "facts_hit": hits,
        "facts_missed": [f for f in facts if f not in hits],
        "cited": cited,
        "abstained": did_abstain,
        "correct": bool(correct),
    }
