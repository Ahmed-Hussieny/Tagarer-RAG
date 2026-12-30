"""Conservative checks for explicit quantitative units, labeled table cells and ratios."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

from app.core.report_library import norm

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬−", "01234567890123456789.,-")
_NUMBER = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?"
_FIGURE = re.compile(rf"(?<![\w.])({_NUMBER})(?![\d.])")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_YEAR_CELL = re.compile(r"((?:19|20)\d{2})(?:\s*(م|[EePpFf]))?")
_AMOUNT = re.compile(
    rf"(?<![\w.])(?P<value>{_NUMBER})\s+(?P<scale>trillion|billion|million|thousand|تريليون|مليار|مليون|[اأ]لف)"
    r"(?=\W|$)(?:\s+(?P<currency>(?:saudi\s+)?riyals?|sar|usd|(?:us\s+)?dollars?|ريال(?: سعودي)?|دولار(?: امريكي)?))?",
    re.IGNORECASE,
)
_SCALES = {"thousand": 1000, "الف": 1000, "million": 10**6, "مليون": 10**6,
           "billion": 10**9, "مليار": 10**9, "trillion": 10**12, "تريليون": 10**12}
_FOOTNOTE = re.compile(r"(?:\[\d{1,2}\]|\*{1,2})$")
_RATIO = re.compile(rf"(?<!\w)({_NUMBER})\s*[÷/／]\s*({_NUMBER})\s*[×x*]\s*100\s*=\s*({_NUMBER})\s*[%٪]")


def number(value):
    text = _FOOTNOTE.sub("", value.strip()).strip().translate(_DIGITS)
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    if not re.fullmatch(_NUMBER, text):
        return None
    try:
        amount = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None
    return -amount if negative else amount


def _currency(text):
    value = norm(text or "")
    if re.search(r"ريال|riyal|sar", value):
        return "SAR"
    if re.search(r"دولار|dollar|usd", value):
        return "USD"
    return ""


def amounts(text):
    for match in _AMOUNT.finditer(norm(text.translate(_DIGITS))):
        yield number(match["value"]), _SCALES[match["scale"]], _currency(match["currency"])


@dataclass(frozen=True)
class Cell:
    indicator: str
    year: str
    value: Decimal
    page: int
    unit: str
    basis: str
    group: str = ""
    footnote: str = ""


def cells(pages):
    """Read explicit pipe tables; require a repeated header on every PDF page.

    Each page starts from a clean state. A visible repeated header is needed on
    continuation pages; an implicit row-to-column join would be unsafe.
    """
    for page, body in pages:
        header = []
        unit = ""
        basis = ""
        for line in body.splitlines():
            if "|" not in line:
                header = []
                n = norm(line)
                unit = next((word for word in _SCALES if re.search(r"(?<!\w)" + word + r"(?!\w)", n)), "")
                unit = " ".join(filter(None, (unit, _currency(line))))
                basis = ("forecast" if re.search(r"متوقع|توقع|forecast|project", n) else
                         "estimate" if re.search(r"تقدير|estimate", n) else
                         "actual" if re.search(r"فعلي|actual", n) else "")
                continue
            parts = [part.strip() for part in line.strip().strip("|").split("|")]
            if len(parts) < 3 or all(re.fullmatch(r"[: -]+", part) for part in parts):
                continue
            if len(parts) > 18:
                header = []
                continue
            years = [_YEAR_CELL.fullmatch(norm(part).translate(_DIGITS)) for part in parts[1:]]
            if all(years):
                candidate = [(match[1], "forecast" if match[2] in {"p", "f"} else
                              "estimate" if match[2] == "e" else basis) for match in years]
                header = candidate if len({year for year, _ in candidate}) == len(candidate) else []
                continue
            if not header or len(parts) != len(header) + 1 or not re.search(r"[^\W\d_]", parts[0]):
                header = []
                continue
            for (year, cell_basis), text in zip(header, parts[1:], strict=True):
                val = number(text)
                suffix = _FOOTNOTE.search(text)
                # Keep the full publisher label, including sex, citizenship,
                # geography, subgroup or aggregate qualifiers as printed.
                if val is not None:
                    yield Cell(parts[0], year, val, page, unit, cell_basis, parts[0],
                               suffix[0] if suffix else "")


def conflicts(claim, citations):
    """Return true only when an explicit claim conflicts with cited evidence."""
    statement = claim.translate(_DIGITS)
    for value, scale, currency in amounts(statement):
        evidence = [(v, s, c) for text in citations for v, s, c in amounts(text) if v == value]
        if evidence and not any(s == scale and (not currency or not c or currency == c)
                                for _, s, c in evidence):
            return True
    for ratio in _RATIO.finditer(statement):
        numerator, denominator, value = [number(raw) for raw in ratio.groups()]
        if denominator is None or not denominator:
            return True
        quantum = Decimal(1).scaleb(value.as_tuple().exponent)
        if abs(numerator * 100 / denominator - value) > quantum / 2:
            return True
    matches = []
    claim_norm = norm(statement)
    years = {item for item in _YEAR.findall(statement) if item}
    if len(years) != 1:
        return False
    claim_numbers = {number(match[1]) for match in _FIGURE.finditer(statement) if match[1] not in years}
    if not claim_numbers:
        return False
    for text in citations:
        for cell in cells([(0, text)]):
            if cell.year in years and len(cell.indicator) >= 5 and re.search(
                r"(?<!\w)" + re.escape(norm(cell.indicator)) + r"(?!\w)", claim_norm
            ):
                matches.append(cell)
    # A competing cell with the same year and explicit label is a hard mismatch.
    return bool(matches) and not any(cell.value in claim_numbers for cell in matches)
