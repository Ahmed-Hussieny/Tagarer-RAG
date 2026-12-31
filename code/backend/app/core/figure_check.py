"""Figures an answer may state without the cited passage printing them verbatim.

Three narrow cases, each re-computed here rather than trusted: a calculation from
figures the answer has already cited, the same amount in another scale, and a small
number the passage spells out in words.
"""
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from itertools import permutations
import re

from app.core.claim_evidence import _SCALES, amounts
from app.core import places
from app.core.report_library import norm

_YEAR = re.compile(r"(?:19|20)\d{2}")
_VISION = re.compile(r"(?:(?:رؤية|رؤيه|Vision)(?:\s+(?:المملكة|المملكه|العربية|العربيه|السعودية|السعوديه|Saudi))*|(?:إكسبو|اكسبو|Expo)(?:\s+(?:الرياض|Riyadh))?)\s+2030", re.IGNORECASE)  # a name, not a period
_GROUPED = re.compile(r"\d{1,3}(?:[,٬]\d{3})+")  # "2,022" in a table is an amount, not a year
_YEAR_WORD = re.compile(r"(?<![\d.,])(?:19|20)\d{2}(?![\d.,]\d|\d)")
_CALCULATION = re.compile(
    r"[÷/×≈]|بناء علي|therefore|(?<!\w)(?:و|ف)?(?:ب|ل)?(?:ال)?جمع(?:ها|هما|هم)?(?!\w)|adding|نسب|فرق|فارق|زياد|زاد|ارتف|نمو|نما|انخف|تراجع|نقص|تغير|يعادل|تعادل|يساو|تساو|محسوب|يمثل|تمثل|يشكل|تشكل|حصه|ضعف|اضعاف|اجمال|مجموع|"
    r"share|ratio|percent|difference|increase|rose|grew|growth|decrease|decline|fell|change|total|sum|times|represent"
)
_ADDED = r"(?<!\w)(?:و|ف)?(?:ب|ل)?(?:ال)?جمع(?:ها|هما|هم)?(?!\w)"  # "بجمع", "ناتج جمع", not "جمعية"
_SUM = re.compile(rf"اجمال|مجموع|{_ADDED}|total|sum|combined|adding")
_WORKED_OUT_BELOW = re.compile(rf"{_ADDED}|مجموع|adding|the sum of")
_TIMES = re.compile(r"ضعف|اضعاف|مره|مرات|times|fold")
_WORDS = {word: str(value) for value, group in enumerate((
    "واحد واحده one", "اثنان اثنين اثنتان اثنتين عامين two", "ثلاث ثلاثه three", "اربع اربعه four", "خمس خمسه five",
    "ست سته six", "سبع سبعه seven", "ثمان ثماني ثمانيه eight", "تسع تسعه nine", "عشر عشره ten"), 1)
    for word in group.split()}
_PER = ((r"لكل (?:الف|1000)(?!\w)|per thousand", "1000"), (r"لكل (?:عشره|10) (?:الاف|الف)|لكل 10[,.]?000|per (?:ten thousand|10,?000)", "10000"),
        (r"لكل (?:مائه|مايه|مئه) الف|per hundred thousand", "100000"))
_MAX_OPERANDS = 10
_SENTENCE = re.compile(r"(?<=[.!؟?])\s+|\n+")
_FORECAST = re.compile(r"متوقع|يتوقع|تتوقع|توقعات|expected|forecast|projected")
_ESTIMATE = re.compile(r"توقع|تقدير|افتراض|سيناريو|expect|forecast|project|estimat")
_QUARTER = re.compile(r"(?:ال|لل)ربع (الاول|الثاني|الثالث|الرابع)|(first|second|third|fourth) quarter|(?<!\w)(q[1-4])(?!\w)")
_COMPARED = re.compile(r"مقارنه|السابق|السابقه|compared|previous")
# A restriction printed with the figure, and the words that show the answer kept it.
_RESTRICTIONS = {  # name: (printed, kept, looked for in the whole sentence rather than just around the figure)
    "city": (re.compile(r"(?:توزيع|سكان|ترتيب) المدن|المدن (?:الاكثر|الاعلي|الاكبر)|(?:most populous|largest) cities"),
             re.compile(r"مدينه|مدن|المدن|(?<!\w)cit(?:y|ies)(?!\w)"), True),
    "wholesale": (re.compile(r"اسعار الجمله|wholesale price"), re.compile(r"الجمله|wholesale"), True),
    "inbound": (re.compile(r"(?:القادمين|الوافدين|الزوار|السياح) من الخارج|inbound"),
                re.compile(r"الخارج|وافد|القادمين|دولي|inbound|international|abroad"), False),
}


def _plain(text: str) -> str:
    return norm(text).replace("ة", "ه")


_PARTS = (r"(?:ربع|نصف) الاول|first (?:quarter|half)", r"(?:ربع|نصف) الثاني|second (?:quarter|half)", r"ربع الثالث|third quarter",
          r"ربع الرابع|fourth quarter")
# "52,769 − 21,580.2" is a calculation even when the sentence has no word for it.
_WRITTEN = re.compile(r"\d\s*%?\s*[−–+×÷*/]\s*\d|\d\s+-\s+\d")


def spelled(text: str) -> set[str]:
    """Digits for the number words in a passage: 'سبع سنوات' supports '7 سنوات'."""
    plain = _plain(text)
    words = re.findall(r"[^\W\d_]+", plain)
    per = {value for pattern, value in _PER if re.search(pattern, plain)}
    # "Q1" in an answer is the passage's "الربع الأول".
    parts = {str(number) for number, pattern in enumerate(_PARTS, 1) if re.search(pattern, plain)}
    return per | parts | {_WORDS[form] for word in words for form in (word, word[1:] if word[0] in "وبلف" else word) if form in _WORDS}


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
        # "59,174 thousand, about 59.2 million": the first form is printed, the second restates it.
        if any(other and format(other, "f") in evidence_figures and other_scale != scale and abs(other * other_scale / scale - value) <= unit / 2
               for other, other_scale, _ in amounts(claim)):
            found.add(text.rstrip("0").rstrip(".") if "." in text else text)
    # "8.0 مليون" written out as 8,000,000.
    spelled_out = {format((value * scale).normalize(), "f") for value, scale, _currency in amounts(evidence) if value}
    return found | {figure for figure in re.findall(r"\d+", re.sub(r"(?<=\d)[,٬](?=\d{3})", "", claim))
                    if len(figure) > 4 and figure in spelled_out}


def other_base(claim: str, evidence: str) -> bool:
    """The answer says "per thousand" where the passage only ever says "per ten thousand"."""
    said, printed = ({value for pattern, value in _PER if re.search(pattern, _plain(text))} for text in (claim, evidence))
    return bool(said and printed and not said & printed)


def rebased(claim: str, evidence: str, evidence_figures: set[str]) -> set[str]:
    """A printed rate restated per another base: 31.4 per 10,000 people is 3.14 per 1,000."""
    said, printed = ({int(value) for pattern, value in _PER if re.search(pattern, _plain(text))} for text in (claim, evidence))
    found = set()
    for base in printed:
        for other in said - {base}:
            for value in filter(None, map(_decimal, evidence_figures)):
                if _digits(format(value, "f")) > 1 and not _YEAR.fullmatch(format(value, "f")):
                    found.add(format((value * other / base).normalize(), "f"))
            found.add(str(max(base, other) // min(base, other)))
    return found


_ESTIMATE_COLUMN = re.compile(r"تقدير\w*\s+(?:ال)?ميزاني\w*(?:\s+(?:عام\s+)?20\d{2}م?)?\s*\**\s*\|?\s*(?:ال)?فعلي\w*|budget(?:\s+20\d{2})?\s*\|?\s*actual")
_PLANNED = re.compile(r"تقدير|ميزاني|مقدر|مستهدف|متوقع|budget|estimat|forecast")


_ROW_TOKEN = re.compile(r"\d[\d,٬٫.]*[%٪]?|[^\s|]+")


def row_year(figure: str, claim: str, passages: list[tuple[str, str]], read) -> str:
    """The year of the table row that prints the figure, when the answer dates it to another year.

    Only tables whose rows start with their year ("2022 | 120,274 | ... 2023 | 77,739 | ...") are judged.
    """
    said = set(_YEAR_WORD.findall(claim))
    found = ""
    for text, _title in passages:
        tokens = [match[0].rstrip(".,%٪") for match in _ROW_TOKEN.finditer(text)]
        years = [bool(_YEAR.fullmatch(token)) for token in tokens]
        numeric = [token[:1].isdigit() for token in tokens]
        starts = [at for at, year in enumerate(years) if year and not (at and years[at - 1]) and at + 1 < len(tokens)
                  and numeric[at + 1] and not years[at + 1]]
        for at, token in enumerate(tokens):
            if not numeric[at] or years[at] or figure not in read(token):
                continue
            begin = at
            while begin and numeric[begin - 1]:
                begin -= 1
            head = [start for start in starts if begin <= start < at]
            widths = {second - first for first, second in zip(starts, starts[1:])}
            # A row is a year and two or more values: with one value, the year may as well follow it.
            if not head or not years[begin] or len(starts) < 3 or (at - head[-1]) >= max(widths) or min(widths) < 3:
                return ""
            if not said or tokens[head[-1]] in said:
                return ""
            found = tokens[head[-1]]
    return found


def budgeted(figure: str, claim: str, passages: list[tuple[str, str]], read) -> bool:
    """True when a table "estimate | actual" prints the figure first in its row and the answer gives it as the outcome."""
    spot = next((match for match in re.finditer(r"\d[\d,٬٫.]*", claim) if figure in read(match[0].rstrip(".,"))), None)
    clause = _plain(re.split(r"[،؛,](?!\d)", claim[:spot.start()])[-1]) if spot else ""
    if not spot or _PLANNED.search(clause + _plain(claim[spot.end():spot.end() + 25])):
        return False
    judged = False
    for text, _title in passages:
        plain = _plain(text)
        header = _ESTIMATE_COLUMN.search(plain)
        for match in re.finditer(r"(?<![\d.,])\d[\d,٬٫.]*", plain):
            if figure not in read(match[0].rstrip(".,")):
                continue
            row = header and re.match(r"\s*[%٪]?\s*\|?\s*\d[\d,٬٫.]*\s*[%٪]?(?!\s*\|?\s*[\d(])", plain[match.end():])
            label = header and re.search(r"[^\W\d_][)%٪]?\s*\|?\s*$", plain[:match.start()])
            if not (row and label and 0 <= match.start() - header.end() < 400):
                return False
            judged = True
    return judged


_GCC = re.compile(r"(?:دول )?(?:مجلس التعاون|الخليج)|(?<!\w)gcc(?!\w)")
_MEMBER = re.compile(r"(?<!\w)(?:السعوديه|قطر|البحرين|الكويت|الامارات|عمان|saudi arabia|ksa|qatar|bahrain|kuwait|uae|oman)\s*[:|]?\s*$")


def member_only(figure: str, claim: str, passages: list[tuple[str, str]], read) -> bool:
    """True when a figure given for the GCC as a whole is printed in the same report as one member's value."""
    text = _plain(claim)
    if not _GCC.search(text) or _digits(figure) < 3 or re.search(r"السعودي|المملكه|قطر|البحرين|الكويت|الامارات|عمان|saudi|qatar|bahrain|kuwait|uae|oman", text):
        return False
    member = False
    for body, _title in passages:
        for _sentence, _near, before in _spots(figure, body, read):
            if re.search(r"(?:الاجمالي|المجموع|الجمله|total|مجلس التعاون|gcc)\W*$", before):
                return False
            member = member or bool(_MEMBER.search(before))
    return member


_LONG_NUMBER = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:[,٬]\d{3}){2,}|\d{7,})(?![\d]|[.,]\d)")
_SHARE = re.compile(r"(?<![\d.,])(\d{1,2}(?:[.٫]\d+)?)\s*[%٪]")
_ABOUT = re.compile(r"(?:نحو|حوالي|قرابة|يقارب|تقريبا|تقريبًا|about|approximately|around|roughly)\s*$", re.IGNORECASE)


def rounded_estimates(answer: str, printed: set[str]) -> str:
    """Write a count worked out from a rounded percentage as the estimate it is.

    38.6% of 56,003,014 is known to about 28,000 people, so "21,617,162" claims digits nobody published: it becomes
    "about 21.6 million", with as many digits as the percentage has. Counts that a passage prints are left alone.
    """
    arabic = bool(re.search("[ء-ي]", answer))
    lines = []
    shares = [(Decimal(match[1].replace("٫", ".")), len(re.sub(r"\D", "", match[1]))) for match in _SHARE.finditer(answer)]
    wholes = {Decimal(re.sub(r"[,٬]", "", match[0])) for match in _LONG_NUMBER.finditer(answer)}
    for line in answer.split("\n"):
        numbers = {match[0]: Decimal(re.sub(r"[,٬]", "", match[0])) for match in _LONG_NUMBER.finditer(line)}
        for text, value in numbers.items():
            if format(value, "f") in printed:
                continue
            for share, digits in shares:
                margin = Decimal(1).scaleb(share.as_tuple().exponent) / 200
                if digits > 1 and any(format(whole, "f") in printed and abs(value - whole * share / 100) <= whole * margin
                                      for whole in wholes if whole != value):
                    size, word = (10**9, ("مليار", "billion")) if value >= 10**9 else (10**6, ("مليون", "million"))
                    scaled = value / size
                    places = max(0, digits - len(str(int(scaled))))
                    short = f"{scaled.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)} {word[0 if arabic else 1]}"
                    at = line.index(text)
                    lead = "" if _ABOUT.search(line[:at]) else "نحو " if arabic else "about "
                    line = f"{line[:at]}{lead}{short}{line[at + len(text):]}"
                    break
        lines.append(line)
    return "\n".join(lines)


_ADDITION = re.compile(r"\d[\d,٬]*(?:\.\d+)?(?:\s*\+\s*\d[\d,٬]*(?:\.\d+)?)+")


def written_sums(claim: str, operands: list[str]) -> set[Decimal]:
    """Totals of the additions a sentence writes out ("420 + 1,034 + 103"), when every term is a verified figure."""
    verified, totals = {_decimal(figure) for figure in operands}, set()
    for addition in _ADDITION.findall(claim):
        terms = [_decimal(re.sub(r"[,٬]", "", term).strip()) for term in addition.split("+")]
        if all(term is not None and term in verified for term in terms):
            totals.add(sum(terms))
    return totals


_TERM = r"(\d[\d,٬]*(?:\.\d+)?)\s*(%|٪)?"
_UNIT_WORDS = r"(?:\s*(?:مليار|مليون|ألف|تريليون|ريال|دولار|سعودي|أمريكي|نسمة|شخص|بالغ|billion|million|thousand|SAR|USD|riyals?|dollars?)(?!\w)){0,3}"
_OPERATION = re.compile(rf"(?=(?<![\d.,]){_TERM}{_UNIT_WORDS}\s*([+÷/×*−–])\s*{_TERM})", re.IGNORECASE)


def written_results(claim: str, missing: set[str], percents: set[str], operands: list[str]) -> set[str]:
    """Missing figures that a calculation written out in the sentence really gives, from verified terms.

    "457.7 ÷ 1,212.3 = 0.3776", "6.9 ÷ 0.28 ≈ 24.6, then 24.6 × 0.72 ≈ 17.7": each step is computed again here.
    """
    known = {value for figure in operands if (value := _decimal(figure)) is not None}
    fractions = {value / 100 for value in known if format(value, "f") in percents}  # 28% written as 0.28
    found: set[str] = set()
    for _step in range(3):
        for a, a_percent, sign, b, b_percent in _OPERATION.findall(claim):
            left, right = (_decimal(re.sub("[,٬]", "", term)) for term in (a, b))
            if not {left, right} <= known | fractions or not right:
                continue
            found |= {figure for figure in missing if _decimal(figure) in {left, right} & fractions}
            result = {"+": left + right, "−": left - right, "–": left - right, "×": left * right, "*": left * right}.get(sign, left / right)
            if sign in "×*÷/":
                result *= (Decimal("0.01") if a_percent else 1) * ((Decimal("0.01") if sign in "×*" else 100) if b_percent else 1)
            # 457.7 and 1,212.3 are themselves rounded, so their ratio is known only that closely.
            slack = 0 if sign in "+−–" else abs(result) * sum(
                Decimal(1).scaleb(term.as_tuple().exponent) / 2 / abs(term) for term in (left, right) if term.as_tuple().exponent < 0 and term)
            for figure in missing - found:
                target = _decimal(figure)
                if target is None or _YEAR.fullmatch(figure) or _digits(figure) < 2 or figure in percents:
                    continue
                if abs(result - target) <= Decimal(1).scaleb(target.as_tuple().exponent) / 2 + slack:
                    found.add(figure)
                    known.add(target)
    return found


def worked_out_below(following: str) -> bool:
    """Whether the next sentence is the addition that gives a total stated before it."""
    return bool(_WORKED_OUT_BELOW.search(_plain(following)))


_EDITION = re.compile(r"(?:تقرير|التقرير|نشرة|النشرة|نسخة|إصدار|report|bulletin|edition)(?:\s+(?!عام|لعام|سنة)[^\d\s.،؛:]+){0,8}\s+(?:لعام|عام|سنة|لسنة|for|of)?\s*((?:19|20)\d\d)(?!\d)م?", re.IGNORECASE)
_REPORTS = re.compile(r"ذكر|يذكر|تذكر|ذُكر|ورد|يورد|تورد|أورد|(?<!\w)[يت]رد(?!\w)|[يت]عرض|[يت]وضح|[يت]بين|(?:نسخة|إصدار|edition)|يشير|تشير|states?|reports? that|mentions?", re.IGNORECASE)


def without_editions(claim: str, titles: list[str]) -> tuple[str, set[str]]:
    """The sentence without the years that only name a cited report: "تقرير 2021 يذكر أن ..." dates no figure."""
    if not _REPORTS.search(claim):
        return claim, set()
    known = {year for title in titles for year in _YEAR_WORD.findall(title)}
    named = {match[1] for match in _EDITION.finditer(claim) if match[1] in known}
    plain = _EDITION.sub(lambda match: match[0].replace(match[1], "") if match[1] in named else match[0], claim)
    return plain, named - set(_YEAR_WORD.findall(plain))


def derived(claim: str, missing: set[str], percents: set[str], operands: list[str],
            corrections: dict[str, str] | None = None, shares: set[str] = frozenset()) -> set[str]:
    """Figures of the claim that follow by one arithmetic step from already verified operands.

    A share cut off instead of rounded (74.8 for 74.885) is accepted only when the caller
    collects corrections, and is then reported with its rounded value.
    """
    text = _plain(claim)
    if not missing or not (_CALCULATION.search(text) or _WRITTEN.search(claim)):
        return set()
    values = [value for figure in dict.fromkeys(operands) if not _YEAR.fullmatch(figure)
              and (value := _decimal(figure))][-_MAX_OPERANDS:]
    found = written_results(claim, missing, percents | shares, operands)
    written = written_sums(claim, operands)
    for figure in missing:
        target = _decimal(figure)
        if target is not None and target in written:
            found.add(figure)
            continue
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
        if figure not in percents and _digits(figure) > 2:  # "38.6% of 56,003,014 is 21.6 million", both stated
            stated = [value for value in values if format(value, "f") in operands and _digits(format(value, "f")) > 1]
            results += [share * whole / 100 / scale for share in stated if format(share, "f") in percents | shares
                        for whole in stated if whole > 1000 for scale in (1, 10 ** 3, 10 ** 6, 10 ** 9)]
        if any(abs(result - target) <= unit / 2 for result in results):
            found.add(figure)
        elif corrections is not None and figure in percents and _digits(figure) > 1:
            cut = {result.quantize(unit, ROUND_HALF_UP) for result in results if 0 < result - target < unit}
            if len(cut) == 1:
                found.add(figure)
                corrections[figure] = format(cut.pop(), "f")
    return found


def _spots(figure: str, passage: str, read) -> list[tuple[str, str, str]]:
    """Where a passage prints a figure: (whole sentence, the words just around it, the text before it)."""
    spots, passed = [], ""
    for sentence in _SENTENCE.split(passage):
        if figure in read(sentence):
            for match in re.finditer(r"\d[\d,٬٫.]*", sentence):
                if figure in read(match[0].rstrip(".,")):
                    spots.append((_plain(sentence), _plain(sentence[max(0, match.start() - 110):match.end() + 60]),
                                  _plain(f"{passed} {sentence[:match.start()]}"[-400:])))
        passed = f"{passed} {sentence}"[-400:]
    return spots


def _same(figure: str, printed: str, read) -> bool:
    """The printed number is the figure, or the figure rounded into thousands, millions or billions."""
    if figure in read(printed):
        return True
    value, target = _decimal(re.sub(r"[,٬]", "", printed).replace("٫", ".")), _decimal(figure)
    if value is None or target is None or value < 1000 or _digits(figure) < 3:
        return False
    half = Decimal(1).scaleb(target.as_tuple().exponent) / 2
    return any(abs(value / scale - target) <= half for scale in (10**3, 10**6, 10**9))


def misdated(figure: str, claim: str, passages: list[tuple[str, str]], read) -> bool:
    """True when the answer puts "in 2010" right before a figure that the source dates otherwise.

    Needed when both sentences name both years, as in "32.2m in 2022, up 34% since 2010".
    Only running text is judged: a chart's years follow its values.
    """
    spot = next((match for match in re.finditer(r"\d[\d,٬٫.]*", claim) if figure in read(match[0].rstrip(".,"))
                 and not _YEAR.fullmatch(match[0].rstrip(".,"))), None)
    before = _YEAR_WORD.findall(claim[:spot.start()]) if spot else []
    if not before:
        return False
    judged = False
    for text, _title in passages:
        for sentence in _SENTENCE.split(_VISION.sub("الرؤية", text)):
            if len(re.findall(r"\d[\d,٬٫.]*", sentence)) > 10:
                if any(_same(figure, match[0].rstrip(".,"), read) for match in re.finditer(r"\d[\d,٬٫.]*", sentence)):
                    return False
                continue
            for match in re.finditer(r"\d[\d,٬٫.]*", sentence):
                if _YEAR.fullmatch(match[0].rstrip(".,")) or not _same(figure, match[0].rstrip(".,"), read):
                    continue
                earlier = _YEAR_WORD.findall(sentence[:match.start()])
                if not earlier or before[-1] in earlier or before[-1] in sentence[match.end():match.end() + 40]:
                    return False
                judged = True
    return judged


def wrong_year(figure: str, years: set[str], passages: list[tuple[str, str]], read) -> bool:
    """True when every sentence printing the figure dates it to other years than the answer does."""
    dated = []
    for text, title in passages:
        for sentence, _near, _before in _spots(figure, text, read):
            printed = {item for item in read(_GROUPED.sub(" ", _VISION.sub("الرؤيه", sentence))) if _YEAR.fullmatch(item)}
            if not printed:
                return False
            if _COMPARED.search(sentence):
                printed |= {item for item in read(title) if _YEAR.fullmatch(item)}
            dated.append(printed)
    return bool(years and dated) and not any(years & printed for printed in dated)


def _quarter(before: str) -> str:
    """The quarter a figure belongs to in running text: the last one named before it, unless a whole year follows it."""
    found = list(_QUARTER.finditer(before))
    if not found or "|" in before[found[-1].start():] or re.search(r"حتي|(?<!\w)الاجمالي(?!\w)", before[found[-1].start() - 12:]):
        return ""
    later = before[found[-1].end() + 20:]
    return "" if _YEAR.search(later) else next(filter(None, found[-1].groups()))


def scope_notes(claim: str, figures: list[str], setting: str, passages: list[tuple[str, str]], read) -> list[tuple[str, str]]:
    """Restrictions the source prints with a figure that the answer left out: (restriction, figure)."""
    stated, around = _plain(claim), _plain(f"{setting} {claim}")
    forecast = _FORECAST.search(stated)
    notes = []
    for figure in figures:
        spots = [spot for text, _title in passages for spot in _spots(figure, text, read)]
        if not spots:
            continue
        own = [spot for spot in spots if places.left_out(spot[2]) or not places.foreign(spot[2][-60:], around)]
        if not own:
            notes.append(("foreign", figure))
            continue
        spots = own
        shown = next((match[0].rstrip(".,") for match in re.finditer(r"\d[\d,٬٫.]*", claim)
                      if figure in read(match[0].rstrip(".,"))), figure)
        if (forecast and stated.find(_plain(shown)) > forecast.start()
                and not any(_ESTIMATE.search(sentence) for sentence, _, _ in spots)):
            notes.append(("recorded", shown))
        quarters = {_quarter(before) for _, _, before in spots}
        if len(quarters) == 1 and "" not in quarters and not _QUARTER.search(around):
            notes.append((f"quarter:{quarters.pop()}", shown))
        missing = {places.left_out(before) for *_words, before in spots}
        if len(missing) == 1 and all(missing) and not set(*missing) & {key for *_span, key in places.countries(around)}:
            notes.append((f"without:{'|'.join(*missing)}", shown))
        for name, (printed, kept, whole_sentence) in _RESTRICTIONS.items():
            if not kept.search(around) and all(printed.search(sentence if whole_sentence else near) for sentence, near, _ in spots):
                notes.append((name, shown))
    return notes


_RANKING = re.compile(r"(?<!\w)(?:اكثر|اعلي|اكبر|ترتيب|most|highest|largest|top)(?!\w)")


def unordered(question: str, items: list[str]) -> str:
    """The first item larger than the one above it in a "top N" list: often a different kind of thing."""
    if len(items) < 3 or not _RANKING.search(_plain(question)):
        return ""
    values = []
    for item in items:
        text = re.sub(r"(?<!\d)(?:19|20)\d{2}(?!\d)", " ", item)
        amount = next(((value * scale, format(value, "f")) for value, scale, _currency in amounts(text) if value), None)
        plain = re.search(r"\d{1,3}(?:[,٬]\d{3})+|\d+(?:[.٫]\d+)?", text)
        if amount is None and plain:
            amount = (_decimal(re.sub(r"[,٬]", "", plain[0]).replace("٫", ".")), plain[0])
        if amount is None or amount[0] is None:
            return ""
        values.append(amount)
    return next((below[1] for above, below in zip(values, values[1:]) if below[0] > above[0]), "")


_REALIZED = {"تصل": "وصلت", "يصل": "وصل", "تبلغ": "بلغت", "يبلغ": "بلغ", "ينمو": "نما", "تنمو": "نمت", "يرتفع": "ارتفع",
             "ترتفع": "ارتفعت", "ينخفض": "انخفض", "تنخفض": "انخفضت", "يسجل": "سجل", "تسجل": "سجلت"}
_AR_FORECAST = re.compile(r"(?:من المتوقع|يُ?توقع|تُ?توقع)\s+أن\s+(" + "|".join(_REALIZED) + r")(?!\w)")


def _listed(keys: str) -> str:
    """Country names for a reader: "الإمارات|قطر" becomes "الإمارات وقطر"."""
    return " و".join(places.SPELLED.get(key, key) for key in keys.split("|"))


def amend(claim: str, notes: list[tuple[str, str]], arabic: bool) -> str:
    """Correct a sentence from the source instead of warning about it: a recorded value is not a
    forecast, a quarterly value names its quarter, and a total names the countries it leaves out. Other restrictions cannot be fixed by wording."""
    for name, shown in notes:
        kind, _, quarter = name.partition(":")
        if kind == "recorded" and arabic:
            claim = _AR_FORECAST.sub(lambda match: _REALIZED[match[1]], claim)
        elif kind in {"quarter", "without"} and arabic:
            label = f"(الربع {quarter.replace('الاول', 'الأول')})" if kind == "quarter" else f"(لا تشمل {_listed(quarter)})"
            at = claim.find(shown)
            stop = re.compile(r"\s*(?:\[Doc|[،,؛.!؟](?!\d)|$|\n)").search(claim, at + len(shown)) if at >= 0 else None
            if stop and label not in claim:
                claim = f"{claim[:stop.start()]} {label}{claim[stop.start():]}"
    return claim


_NOTE_TEXT = {
    "foreign": ("{} في المصدر عن دولة أخرى.", "In the source, {} belongs to another country. Name it, or leave the figure out."),
    "city": ("{} في المصدر عن المدينة، وليس عن المنطقة الإدارية.",
             "In the source, {} belongs to a city, not to a region. If regions were asked, remove it and say that fewer are available."),
    "order": ("القائمة ليست مرتبة تنازليًا عند {}، وقد تضم عنصرًا من نوع مختلف عن المطلوب.",
              "The list is not in descending order at {}. An item may not be the kind of thing asked for, such as a city in a list of regions; "
              "remove it, and say if fewer items than requested are available."),
    "recorded": ("المصدر يذكر {} كقيمة مسجّلة، وليست متوقعة.", "The source reports {} as recorded, not as a forecast."),
    "quarter": ("{} في المصدر عن {quarter} فقط، وليس عن السنة كاملة.", "In the source, {} covers {quarter} only, not the full year."),
    "without": ("{} في المصدر لا يشمل كل الدول.", "In the source, {} leaves out {places}. Say so."),
    "wholesale": ("{} في المصدر عن أسعار الجملة، وليس أسعار المستهلك.", "In the source, {} refers to wholesale prices, not consumer prices."),
    "inbound": ("{} في المصدر عن القادمين من الخارج فقط، وليس الإجمالي.", "In the source, {} covers inbound visitors only, not the total."),
}


def describe(notes: list[tuple[str, str]], language: str) -> list[str]:
    """One line per restriction, naming all the figures it applies to."""
    grouped: dict[str, list[str]] = {}
    for name, figure in notes:
        if figure not in grouped.setdefault(name, []):
            grouped[name].append(figure)
    lines = []
    for name, figures in grouped.items():
        kind, _, quarter = name.partition(":")
        ar = language == "ar"
        listed = (" و" if ar else " and ").join(filter(None, [("، " if ar else ", ").join(figures[:-1]), figures[-1]]))
        if ar and kind not in {"recorded", "order"}:
            listed = ("الرقم " if len(figures) == 1 else "الأرقام ") + listed
        lines.append(_NOTE_TEXT[kind][0 if ar else 1].format(
            listed, places=_listed(quarter), quarter=f"الربع {quarter.replace('الاول', 'الأول')}" if ar else quarter if quarter.startswith("q") else f"the {quarter} quarter"))
    return lines
