"""Find passages in the evidence that state different values for the same thing.

Two kinds are recognised with certainty: a target for one year with two values, and one amount printed in
two scales ("91 مليون" and "91 مليار"). Anything less explicit is left to the reader.
"""
from decimal import Decimal
import re

from app.core import page_index
from app.core.claim_evidence import _SCALES, amounts
from app.core.places import plain

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_TARGET = re.compile(r"مستهدف[^.،؛]{0,90}")
_PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*[%٪]")
_AR_SCALE = {1000: "ألف", 10**6: "مليون", 10**9: "مليار", 10**12: "تريليون"}


def _topic(text: str, start: int) -> set[str]:
    return {word for word in page_index.tokens(text[max(0, start - 260):start + 90]) if len(word) > 2 and not word[0].isdigit()} - page_index.FILLER


def _targets(text: str):
    for match in _TARGET.finditer(text):
        years, values = set(_YEAR.findall(match[0])), _PERCENT.findall(match[0])
        if len(years) == 1 and values:
            yield years.pop(), tuple(dict.fromkeys(values)), _topic(text, match.start())


def find(answer: str, contexts) -> list[str]:
    """Sentences that report each disagreement touching a figure of the answer, with [Doc N] markers."""
    body = plain(re.sub(r"\[[^\]]*\]", "", answer))
    arabic = bool(re.search("[ء-ي]", answer))
    texts = [plain(ctx.text) for ctx in contexts]
    sentences = []
    targets = [(number, *target) for number, text in enumerate(texts, 1) for target in _targets(text)]
    for index, (first, year, values, topic) in enumerate(targets):
        for second, other_year, others, other_topic in targets[index + 1:]:
            if first == second or year != other_year or set(values) & set(others) or len(topic & other_topic) < 6:
                continue
            if year in body and any(re.search(rf"(?<![\d.]){re.escape(value)}\s*[%٪]", body) for value in (*values, *others)):
                left, right = ((" و" if arabic else " and ").join(f"{value}%" for value in group) for group in (values, others))
                sentences.append(
                    f"تختلف المصادر في مستهدف {year}: {left} [Doc {first}] مقابل {right} [Doc {second}]، ولا توضح سبب الاختلاف." if arabic else
                    f"The sources disagree on the {year} target: {left} [Doc {first}] versus {right} [Doc {second}], without explaining why.")
    printed = [(number, value, scale, text) for number, text in enumerate(texts, 1) for value, scale, _ in amounts(text) if value and abs(value) >= 10]
    for value, scale, _currency in amounts(body):
        if not value or abs(value) < 10:
            continue
        same = [item for item in printed if item[2] == scale and _close(item[1], value)]
        other = [item for item in printed if item[2] != scale and _close(item[1], value)]
        for number, own, _, text in sorted(same, key=lambda item: abs(item[1] - value)):
            for second, shown, second_scale, second_text in other:
                words, others = (_topic(chunk, _find(chunk, amount)) for chunk, amount in ((text, own), (second_text, shown)))
                if number != second and len(words & others) >= 5 and _same_year(text, own, second_text, shown):
                    number_text = format(own.normalize(), "f")
                    sentences.append(
                        f"تختلف وحدة هذا الرقم بين المصادر: {number_text} {_AR_SCALE[scale]} [Doc {number}] مقابل "
                        f"{format(shown.normalize(), 'f')} {_AR_SCALE[second_scale]} [Doc {second}]، والأرجح أن إحداهما خطأ في كتابة الوحدة." if arabic else
                        f"The sources print this figure in different units: {number_text} ({scale:,}) [Doc {number}] versus {shown} ({second_scale:,}) [Doc {second}].")
                    break
            else:
                continue
            break
    return list(dict.fromkeys(sentences))[:2]


_PART = re.compile(r"(?:ال)?(?:ربع|نصف) (?:الاول|الثاني|الثالث|الرابع)|شهر|quarter|half")


def part_above_whole(answer: str) -> list[str]:
    """A quarter far larger than the year that contains it means that one source misprinted the unit."""
    if not re.search("[ء-ي]", answer):
        return []
    whole, parts = [], []
    for sentence in re.split(r"(?<=[.!؟?])\s+|\n+", answer):
        marker = re.search(r"\[Doc \d+\]", sentence)
        text = plain(re.sub(r"\[[^\]]*\]", "", sentence))
        years, found = set(_YEAR.findall(text)), [item for item in amounts(text) if item[0]]
        if marker and len(years) <= 1 and len(found) == 1:
            value, scale, _currency = found[0]
            (parts if _PART.search(text) else whole).append((years, value, scale, _topic(text, 0), marker[0]))
    for years, value, scale, topic, marker in whole:
        for other_years, other, other_scale, _other_topic, other_marker in parts:
            if (not other_years or years == other_years) and value * scale * 20 < other * other_scale:
                return [f"رقم السنة كاملة ({format(value.normalize(), 'f')} {_AR_SCALE[scale]} {marker}) أصغر من رقم جزء منها "
                        f"({other:,} {_AR_SCALE[other_scale]} {other_marker})، والأرجح أن وحدة أحدهما مكتوبة خطأ في المصدر."]
    return []


def _close(a: Decimal, b: Decimal) -> bool:
    return abs(a - b) <= abs(b) / 100


def _find(text: str, value: Decimal) -> int:
    match = re.search(rf"(?<![\d.]){int(value)}(?!\d)", text)
    return match.start() if match else 0


def _same_year(text: str, value: Decimal, other: str, shown: Decimal) -> bool:
    years = [set(_YEAR.findall(chunk[max(0, at - 260):at + 60])) for chunk, at in ((text, _find(text, value)), (other, _find(other, shown)))]
    return bool(years[0] & years[1])


assert set(_AR_SCALE) == set(_SCALES.values())
