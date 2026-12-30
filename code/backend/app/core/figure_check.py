"""Figures an answer may state without the cited passage printing them verbatim.

Three narrow cases, each re-computed here rather than trusted: a calculation from
figures the answer has already cited, the same amount in another scale, and a small
number the passage spells out in words.
"""
from decimal import Decimal, InvalidOperation
from itertools import permutations
import re

from app.core.claim_evidence import _SCALES, amounts
from app.core.report_library import norm

_YEAR = re.compile(r"(?:19|20)\d{2}")
_CALCULATION = re.compile(
    r"نسب|فرق|فارق|زياد|زاد|ارتف|نمو|نما|انخف|تراجع|نقص|تغير|يعادل|تعادل|يمثل|تمثل|يشكل|تشكل|حصه|ضعف|اضعاف|اجمال|مجموع|"
    r"share|ratio|percent|difference|increase|rose|grew|growth|decrease|decline|fell|change|total|sum|times|represent"
)
_SUM = re.compile(r"اجمال|مجموع|total|sum|combined")
_TIMES = re.compile(r"ضعف|اضعاف|مره|مرات|times|fold")
_WORDS = {word: str(value) for value, group in enumerate((
    "واحد واحده one", "اثنان اثنين اثنتان اثنتين عامين two", "ثلاث ثلاثه three", "اربع اربعه four", "خمس خمسه five",
    "ست سته six", "سبع سبعه seven", "ثمان ثماني ثمانيه eight", "تسع تسعه nine", "عشر عشره ten"), 1)
    for word in group.split()}
_MAX_OPERANDS = 10


def _plain(text: str) -> str:
    return norm(text).replace("ة", "ه")


def spelled(text: str) -> set[str]:
    """Digits for the number words in a passage: 'سبع سنوات' supports '7 سنوات'."""
    words = re.findall(r"[^\W\d_]+", _plain(text))
    return {_WORDS[form] for word in words for form in (word, word[1:] if word[0] in "وبلف" else word) if form in _WORDS}


def _decimal(figure: str) -> Decimal | None:
    try:
        return Decimal(figure)
    except InvalidOperation:
        return None


def _digits(figure: str) -> int:
    return len(figure.replace(".", "").strip("0"))


def rescaled(claim: str, evidence: str, evidence_figures: set[str]) -> set[str]:
    """Figures of the claim that restate a printed amount in another scale (4,649 مليار = 4.649 تريليون)."""
    scales = {value for word, value in _SCALES.items() if re.search(rf"(?<!\w){word}(?!\w)", _plain(evidence))} | {1}
    printed = [value for value in map(_decimal, evidence_figures) if value]
    found = set()
    for value, scale, _currency in amounts(claim):
        text = format(value, "f") if value is not None else ""
        if not value or _digits(text) < 3:
            continue
        unit = Decimal(1).scaleb(value.as_tuple().exponent)
        if any(abs(other * other_scale / scale - value) <= unit / 2
               for other in printed for other_scale in scales if other_scale != scale):
            found.add(text.rstrip("0").rstrip(".") if "." in text else text)
    return found


def derived(claim: str, missing: set[str], percents: set[str], operands: list[str]) -> set[str]:
    """Figures of the claim that follow by one arithmetic step from already verified operands."""
    text = _plain(claim)
    if not missing or not _CALCULATION.search(text):
        return set()
    values = [value for figure in dict.fromkeys(operands) if not _YEAR.fullmatch(figure)
              and (value := _decimal(figure))][-_MAX_OPERANDS:]
    found = set()
    for figure in missing:
        target = _decimal(figure)
        # With several operands, a one-digit result matches some pair by chance too easily.
        if target is None or (_digits(figure) < 2 and len(values) > 2) or _YEAR.fullmatch(figure):
            continue
        unit = Decimal(1).scaleb(target.as_tuple().exponent)
        results = []
        for a, b in permutations(values, 2):
            if figure in percents:
                results += [a * 100 / b, abs(a - b) * 100 / b]
            else:
                results.append(abs(a - b))
                if _SUM.search(text):
                    results.append(a + b)
                if _TIMES.search(text):
                    results.append(a / b)
        if figure not in percents and _SUM.search(text) and len(values) > 2:
            results.append(sum(values))
        if any(abs(result - target) <= unit / 2 for result in results):
            found.add(figure)
    return found
