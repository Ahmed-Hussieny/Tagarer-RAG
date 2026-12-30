"""Retrieve national population tables without dropping sex, nationality or year."""

from dataclasses import dataclass
from decimal import Decimal
import re

from app.core import library_store as library, research_flow, table_research
from app.core.report_library import norm

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_AUTHORITY = re.compile(r"^(?:الهيئة العامة للاحصاء|تعداد السعودية|general authority for statistics)$")
_NATIONAL = re.compile(r"السعودي|(?:ال|لل|بال)مملكة|\bksa\b|\bsaudi\b")
_FEMALE = re.compile(r"نساء|المرأة|اناث|سعوديات|female|women")
_MALE = re.compile(r"ذكور|\bmale\b|\bmen\b")
_SEX = re.compile(r"حسب (?:النوع|الجنس)|الجنسين|\b(?:sex|gender)\b")
_DISCOVER = re.compile(
    r"(?:احدث|ابحث|وين|اين اجد|latest|find).*(?:تقرير|نشرة|report|release).*(?:التقديرات السكانية|تقديرات السكان|population estimates)"
)
_OTHER = re.compile(
    r"الرياض|مكة|جدة|منطقة|محافظة|مدينة|الاردن|المتحدة|الكويت|قطر|البحرين|مصر|\briyadh\b|\bregion\b|سوق العمل|العاملات|بطالة|الخصوبة|فئة عمرية|اطفال|%|قارن|توقع|مستهدف"
)
_BLOCK = re.compile(r"توزيع السكان(?P<group> غير السعوديين| السعوديين)? حسب (?:النوع|الجنس)\s+")
_COUNT = r"((?:\d{1,3}(?:[,٬]\d{3}){1,3}|\d{5,12}))"
_PERCENT = r"\(\s*[%٪]?\s*(\d{1,3}(?:[.٫,]\d+)?)\s*[%٪]?\s*\)"
_PAIR = re.compile(r"الذكور\s+" + _COUNT + r"\s*" + _PERCENT + r"\s+الاناث\s+" + _COUNT + r"\s*" + _PERCENT)
_KEYS = {None: "all", " السعوديين": "saudi", " غير السعوديين": "non_saudi"}
_PERIOD_TITLE = re.compile(r"(?:تعداد|تقديرات سكانية|التقديرات السكانية|population estimates|census)")
_TERMS = (
    '"توزيع السكان حسب النوع" AND الذكور AND الاناث',
    '("التوزيع النسبي والعددي للسكان" OR "توزيع السكان السعوديين حسب النوع") AND الاناث',
)


@dataclass(frozen=True)
class Distribution:
    male: int
    female: int
    male_pct: Decimal
    female_pct: Decimal


def _number(text):
    return int(text.replace(",", "").replace("٬", ""))


def parse_distribution(body):
    text = norm(body)
    counts = {}
    for block in _BLOCK.finditer(text):
        m = _PAIR.match(text, block.end())
        if not m:
            continue
        male, female = _number(m[1]), _number(m[3])
        mp, fp = (Decimal(m[i].replace("٫", ".").replace(",", ".")) for i in (2, 4))
        if (
            not male
            or not female
            or not (0 <= mp <= 100 and 0 <= fp <= 100)
            or abs(mp + fp - 100) > Decimal(".15")
            or abs(Decimal(male) * 100 / (male + female) - mp) > Decimal(".15")
        ):
            continue
        key = _KEYS[block["group"]]
        values = Distribution(male, female, mp, fp)
        if key in counts and counts[key] != values:
            return {}
        counts[key] = values
    if set(counts) == {"all", "saudi", "non_saudi"}:
        if any(
            getattr(counts["all"], sex) != getattr(counts["saudi"], sex) + getattr(counts["non_saudi"], sex)
            for sex in ("male", "female")
        ):
            return {}
    return counts


def intent(question):
    q = norm(question)
    if _DISCOVER.search(q) and (_NATIONAL.search(q) or "الهيئة العامة للاحصاء" in q):
        return "discovery"
    if not _NATIONAL.search(q) or _OTHER.search(q):
        return None
    female, male, dual = bool(_FEMALE.search(q)), bool(_MALE.search(q)), bool(_SEX.search(q))
    if not (female or male or dual):
        return None
    if not re.search(r"سكان|نسمة|تعداد|population|المقيمات|كم عدد|توزيع|how many", q):
        return None
    return "both" if dual or (female and male) else "female" if female else "male"


def find(question, report_id=None):
    q = norm(question)
    years = {int(y) for y in _YEAR.findall(q)}
    if len(years) > 1:
        return []
    candidates = []
    seen = set()
    with library.database() as db:
        for expression in _TERMS:
            rows = db.execute(
                """
                SELECT p.doc,p.page,p.part,p.body,d.title,d.year,d.filename,d.source
                FROM terms JOIN passages p ON p.id=terms.rowid JOIN docs d ON d.id=p.doc
                WHERE terms MATCH ? AND d.published=1 AND p.page>0 AND instr(d.flags,'unpaged')=0
                AND (? IS NULL OR d.id=?) ORDER BY bm25(terms),d.id,p.part LIMIT 150
            """,
                (expression, report_id, report_id),
            )
            for raw in rows:
                row = dict(raw)
                identity = (row["doc"], row["part"])
                if identity in seen:
                    continue
                seen.add(identity)
                title = norm(row["title"])
                year_set = set(_YEAR.findall(title))
                if (
                    not _AUTHORITY.fullmatch(norm(row["source"] or ""))
                    or not _PERIOD_TITLE.search(title)
                    or len(year_set) != 1
                ):
                    continue
                year = int(year_set.pop())
                if (
                    years
                    and year not in years
                    or ("تعداد" in q and "تعداد" not in title and "census" not in title)
                ):
                    continue
                values = parse_distribution(row["body"])
                if values:
                    candidates.append((year, values, row))
            if candidates:
                break
    candidates.sort(
        key=lambda item: (item[0], len(item[1]), item[2]["source"] != "تعداد السعودية"), reverse=True
    )
    research_flow.event(
        "demographic_candidates",
        matched=[
            dict(document=row["doc"], page=row["page"], period=year) for year, _, row in candidates[:12]
        ],
    )
    return candidates


def _publication(language, report_id):
    with library.database() as db:
        rows = db.execute(
            """SELECT id,filename,title,year,source FROM docs WHERE published=1
                        AND (? IS NULL OR id=?) ORDER BY year DESC,id""",
            (report_id, report_id),
        )
        for row in rows:
            title = norm(row["title"])
            if not re.search(r"تقديرات (?:السكانية|سكانية|السكان)|population estimates", title):
                continue
            if not _AUTHORITY.fullmatch(norm(row["source"] or "")) or re.search(
                r"التقرير السنوي|annual report", title
            ):
                continue
            source = dict(
                document_id=row["id"],
                document_name=row["filename"],
                document_title=row["title"],
                publisher=row["source"],
                edition_year=row["year"],
                scope="report",
                chunk_index=0,
                page=None,
                snippet="",
                language=language,
            )
            return table_research.result(
                [
                    "هذه أحدث نشرة تقديرات سكانية أمكن العثور عليها بحسب سنة الفهرس."
                    if language == "ar"
                    else "This is the latest population estimates release found by catalog year."
                ],
                [source],
                language,
            )
    return table_research.result(
        [
            "لم أجد نشرة تقديرات سكانية متخصصة من الهيئة ضمن فهرس التقارير المنشورة."
            if language == "ar"
            else "I did not find a dedicated population estimates publication from GASTAT in the published catalog."
        ],
        [],
        language,
    )


def answer(question, language, report_id=None):
    kind = intent(question)
    if not kind or not library.DEFAULT.is_file():
        return None
    research_flow.event("route", intent="population_demographics_" + kind)
    if kind == "discovery":
        return _publication(language, report_id)
    q = norm(question)
    years = set(_YEAR.findall(q))
    if len(years) > 1:
        return None
    candidates = find(q, report_id)
    split = bool(re.search(r"غير السعوديات|غير السعوديين|non.saudi|citizens and", q))
    citizen = not split and bool(re.search(r"السعوديات|saudi (?:citizen|national|women)", q))
    groups = ("saudi", "non_saudi") if split else ("saudi",) if citizen else ("all",)
    # Keep the newest statistical year. For nationality questions require all
    # named groups to be on the same page and avoid cross-release arithmetic.
    x = next((item for item in candidates if all(group in item[1] for group in groups)), None)
    ar = language == "ar"
    if not x:
        period = (
            (" لعام " + next(iter(years))) if ar and years else (" for " + next(iter(years))) if years else ""
        )
        research_flow.event("abstained", reason="requested_demographic_scope_unverified")
        return table_research.result(
            [
                f"لم أوثّق في المكتبة رقمًا يطابق الجنس والجنسية والفترة المطلوبة{period}."
                if ar
                else f"I could not verify the requested population breakdown{period} in the indexed library."
            ],
            [],
            language,
        )
    year, values, row = x
    census = bool(re.search(r"تعداد|census", norm(row["title"])))
    labels_ar = {"all": "إجمالي السكان", "saudi": "السكان السعوديون", "non_saudi": "السكان غير السعوديين"}
    labels_en = {"all": "All residents", "saudi": "Saudi nationals", "non_saudi": "Non-Saudi residents"}
    label = ("تعداد" if census else "تقديرات") if ar else ("Census" if census else "Estimates")
    lines = [(f"البيانات الموثّقة من {label} {year} [1]." if ar else f"Verified {label} for {year} [1].")]
    for group in groups:
        entry = values[group]
        parts = []
        if kind in ("both", "male"):
            parts.append(
                f"الذكور {entry.male:,} ({entry.male_pct}%)"
                if ar
                else f"Male {entry.male:,} ({entry.male_pct}%)"
            )
        if kind in ("both", "female"):
            parts.append(
                f"الإناث {entry.female:,} ({entry.female_pct}%)"
                if ar
                else f"Female {entry.female:,} ({entry.female_pct}%)"
            )
        lines.append(f"{(labels_ar if ar else labels_en)[group]} · " + "، ".join(parts) + " [1].")
    if not years:
        lines.append(
            "هذه أحدث فترة أمكن توثيقها لهذا التقسيم داخل المكتبة."
            if ar
            else "This is the latest period verified for this breakdown in the indexed library."
        )
    return table_research.result(lines, [table_research.source(row, row["body"])], language)
