"""Grade one final answer against a case. Pure text rules, so a result can always be re-checked by hand.

A reference figure somewhere in the text is not enough. It counts only in a clause about the period that was asked,
in the right unit and with a source marker; an answer that says part of the request is missing is at most partial.
"""
from decimal import ROUND_HALF_UP, Decimal
from hashlib import sha256
from pathlib import Path
import re

VERSION = sha256(Path(__file__).read_bytes()).hexdigest()[:8]

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_EXCERPT = re.compile(r"لا تكفي المقاطع المتاحة|لم أجد في المقاطع|لم أتمكن من توثيق سلسلة|لم أجد في التقارير المفهرسة|لم أجد أدلة|do not establish every")
CRITICAL = {"wrong_period", "wrong_entity", "wrong_indicator", "wrong_unit", "wrong_scope", "unsupported_number", "incomplete_ranking",
            "context_lost", "calculation_error", "wrong_status"}
MINOR = {"conflict_unreported", "citation_mismatch"}


_PART = re.compile(r"(?:ال)?ربع (?:ال[أا]ول|الثاني|الثالث|الرابع|\d)|(?:ال)?نصف ال(?:[أا]ول|ثاني)|\bQ[1-4]\b|\bH[12]\b|first quarter|second quarter|third quarter|fourth quarter"
                   r"|شهر |يناير|فبراير|مارس|[أا]بريل|مايو|يونيو|يوليو|[أا]غسطس|سبتمبر|[أا]كتوبر|نوفمبر|ديسمبر", re.IGNORECASE)
_YEAR = re.compile(r"(?<![\d.,])(?:19|20)\d\d(?![\d]|[.,]\d)")
_AGAINST = re.compile(r"مقارنة|عن (?:ال)?عام|مقابل|compared|versus|against")
_PERCENT = re.compile(r"\s*(?:%|٪|في المئة|في المائة|بالمئة|بالمائة|نقط|percent|per cent)", re.IGNORECASE)
_MISSING = re.compile(
    r"(?:غير|ليست?|ليس) (?:متوف|متاح|مذكور|واضح|موجود|ظاهر)|(?:^|[\s،(])(?:و|ف)?(?:لا|لم) (?:توجد|يوجد|تتوف|يتوف|تتواف|تتضم|يتضم|تذكر|يذكر|تورد|يورد|ترد|يرد|تقدم|يقدم|تعرض|يعرض"
    r"|تعطي|يعطي|تحتوي|يوف|توف|يمكن|أستطيع|أجد|أتمكن|يتم|يسمح|تكفي)|not (?:available|given|stated|provided)|could not|cannot|do(?:es)? not (?:give|state|provide|include)",
    re.IGNORECASE)
# "No single number is printed, but A + B = C": a complete answer when the asked figure is the one worked out.
_NOT_PRINTED = re.compile(r"مباشر|صراح|صريح|directly|explicitly|single (?:number|figure)")
_WORKED_OUT = re.compile(r"[=≈]|بجمع|بالجمع|باحتساب|الحساب|وبناء|يعادل|محسوب|calculat|adding|equals", re.IGNORECASE)
_APPROXIMATE = re.compile(r"(?:نحو|حوالي|قرابة|تقريب|يقارب|about|approximately|around|roughly)", re.IGNORECASE)
_SUM = re.compile(r"(?<![\d.,])(?<![+−–×*÷/] )(?<![+−–×*÷/])(\d[\d,]*(?:\.\d+)?)\s*(%?)\s*([+\-−–×x*÷/])\s*(\d[\d,]*(?:\.\d+)?)\s*(%?)\s*[=≈]\s*(?:نحو |حوالي |about )?(\d[\d,]*(?:\.\d+)?)")


def _plain(text):
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.translate(_DIGITS))
    return re.sub(r"(?<![\d.,])(\d+),(\d{1,2})(?![\d,])", r"\1.\2", text)  # "593,4" on a page is 593.4


def _rounded(form):
    """The reference with one decimal less, when that still leaves a decimal and three digits: 164.56 -> 164.6.

    So the error stays under half a unit of the last digit shown. 46.1 -> 46, 99.7 -> 100 and 2.38 -> 2.4 do not qualify.
    """
    if re.fullmatch(r"\d+\.\d{2,}", form):
        short = str(Decimal(form).quantize(Decimal(1).scaleb(1 - len(form.split(".")[1])), ROUND_HALF_UP))
        return short if len(short.replace(".", "").lstrip("0")) >= 3 else None
    return None


def _places(fact, text):
    """Where a figure is stated: as printed, with more decimals that round to it (153.61 for 153.6), or rounded once."""
    for form in map(_plain, fact.split("|")):
        more = r"\d*" if re.fullmatch(r"\d+\.\d+", form) else ""
        for match in re.finditer(rf"(?<![\d.]){re.escape(form[:-1] if more else form)}{'[0-9]' + more if more else ''}(?![\d]|\.\d)", text):
            if not more or round(float(match[0]) + 1e-9, len(form.split(".")[1])) == float(form):
                yield match
        if (short := _rounded(form)):
            yield from re.finditer(rf"(?<![\d.]){re.escape(short)}(?![\d]|\.\d)", text)
        if re.fullmatch(r"\d+\.\d", form) and len(form) > 3:  # 21.8 (billion) written as "21,802 million"
            for match in re.finditer(r"(?<![\d.,])(\d{4,7})(?= ?(?:مليون|million))", text):
                if round(int(match[1]) / 1000 + 1e-9, 1) == float(form):
                    yield match
        if re.fullmatch(r"\d{7,}", form):  # 12,496,629 written as "12.5 million"
            for match in re.finditer(r"(?<![\d.])(\d+\.\d+)(?= ?(مليون|مليار|million|billion))", text):
                scale = 10 ** (9 if match[2] in ("مليار", "billion") else 6)
                places = len(match[1].split(".")[1])
                if len(match[1]) > 3 and (Decimal(form) / scale).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP) == Decimal(match[1]):
                    yield match


def has(fact, text):
    text = _plain(text)
    return any(True for _ in _places(fact, text))


def _clauses(text):
    """(clause, its line): commas, bullets and sentence ends separate statements about different periods."""
    for line in text.splitlines():
        for clause in re.split(r"(?<!\d)[.؛;•|]|[.؛;•|](?!\d)|،|, (?!\d)", line):
            if clause.strip():
                yield clause, line


def _states(case, fact, text, sources):
    """Whether the answer states this figure for what was asked. Returns (stated, reasons it did not count)."""
    question = case["question"].translate(_DIGITS)
    years, reasons = set(_YEAR.findall(question)), set()
    strict = case.get("strict_period", True)
    for clause, line in _clauses(text):
        bare = re.sub(r"\[\d{1,2}\]", " ", clause)
        for match in _places(fact, bare):
            said = set(_YEAR.findall(_AGAINST.split(bare)[0] if _AGAINST.search(bare, match.end()) else bare))
            if strict and _PART.search(bare) and not _PART.search(question) and not _PART.search(case.get("period", "")):
                reasons.add("partial_period")
            elif strict and len(years) == 1 and not _YEAR.fullmatch(match[0]) and said and not said & years:
                reasons.add("other_period")
            elif case.get("unit") == "%" and float(match[0]) < 1000 and not _PERCENT.match(bare, match.end()):
                reasons.add("unit_missing")
            elif "مليار" in case.get("unit", "") and re.match(r"\s*مليون", bare[match.end():]) and float(match[0]) < 100000:
                reasons.add("wrong_scale")
            elif sources is not None and not any(1 <= int(n) <= len(sources) for n in re.findall(r"\[(\d{1,2})\]", line)):
                reasons.add("uncited")
            else:
                return True, set()
    return False, reasons


def _wrong_sums(text):
    for a, pa, sign, b, pb, total in _SUM.findall(_plain(text)):
        a, b, target = float(a) / (100 if pa else 1), float(b) / (100 if pb else 1), float(total)
        value = {"+": a + b, "×": a * b, "x": a * b, "*": a * b}.get(sign, a / b if sign in "÷/" and b else a - b)
        if not any(abs(value * scale - target) <= max(0.006 * abs(target), 0.06) for scale in (1, 100, 1e-3, 1e-6, 1e-9)):
            return True
    return False


def grade(case, answer, sources=None):
    """Return (outcome, tags). Outcomes: correct, partial, incorrect, abstained_ok, false_abstention.

    sources: the answer's source list. When given, a figure without a valid marker in its paragraph does not count.
    """
    answer = re.sub(r"(?<=[تي])توافر(?!\w)", "توفر", answer)  # "لا تتوافر" is "لا تتوفر"
    text = re.sub(r"\[\d{1,2}\]", " ", answer.translate(_DIGITS))  # "[2]" is a source marker, not the figure 2
    # A visible warning describes a flaw that is still in the answer, so it never counts as correct.
    warned = bool(re.search(r"(?m)^تنبيه:", text))
    body = re.sub(r"(?m)^تنبيه:.*$", "", text)
    excerpt = bool(_EXCERPT.search(body))
    # A quoted passage is not a claim, unless it is about another subject altogether.
    tags = [rule["tag"] for rule in case["forbid"] if (not excerpt or rule["tag"] == "context_lost")
            and re.search(rule["pattern"], body, re.MULTILINE)]
    marked = re.sub(r"(?m)^تنبيه:.*$", "", answer.translate(_DIGITS))
    marked = re.sub(r"(?<=\[\d\])\s*\n(?=\[)|\s*\n(?=\s*\[\d{1,2}\])", " ", marked)  # a marker on its own line belongs to the text above
    stated = [_states(case, fact, _plain(marked), sources) for fact in case["need"]]
    facts = [found for found, _ in stated]
    said = [bool(re.search(pattern, body)) for pattern in case["say"]]
    if warned:
        tags.append("warning_shown")
    if _wrong_sums(text):
        tags.append("calculation_error")
    if set(tags) & CRITICAL:
        return "incorrect", sorted(set(tags))
    if case["answerable"] == "no":
        return ("abstained_ok", tags) if all(said) else ("incorrect", [*tags, "should_abstain"])
    if excerpt:
        return "false_abstention", tags
    tags += sorted({reason for found, reasons in stated if not found for reason in reasons})
    if all(facts) and all(said) and not tags:
        if case["answerable"] == "partial":
            return "partial", ["library_gap"]  # the best answer this library allows, and still not a complete one
        if case.get("estimate") and has(case["estimate"], body) and not _APPROXIMATE.search(body):
            return "partial", ["false_precision"]  # a count from a rounded share, given as if it were counted
        derived = bool(_WORKED_OUT.search(body))
        if not case.get("may_note_gap") and any(_MISSING.search(part) and not (derived and _NOT_PRINTED.search(part)) and not re.search("أخرى|another|other|^\\s*(?:إذا كنت تقصد|if you mean)", part, re.IGNORECASE) for part in re.split(r"(?<=[.؟!])\s", text)):
            return "partial", ["says_incomplete"]
        return "correct", tags
    if any(has(fact, body) for fact in [*case["need"], *case["partial"]]) or (said and any(said) and not case["need"]):
        return "partial", tags
    return "incorrect", [*tags, "missing_answer"]


SCORE = {"correct": 1.0, "abstained_ok": 1.0, "partial": 0.5, "false_abstention": 0.0, "incorrect": -1.0}
