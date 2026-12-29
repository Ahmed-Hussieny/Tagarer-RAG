"""Answer budget revenue questions from aligned, full-year Ministry of Finance evidence."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import re

from app.core import library_store as library, research_flow, table_research
from app.core.report_library import norm

_YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d)")
_HEADING = re.compile(r"الايرادات الفعلية حتي الربع الرابع من السنة المالية[^()]{0,40}\((20\d{2})م?\)")
_COLUMNS = re.compile(
    r"الربع الاول\s*[| ]+الربع الثاني\s*[| ]+الربع الثالث\s*[| ]+الربع الرابع\s*[| ]+الاجمالي"
)
_AMOUNT = r"(\d{1,3}(?:[,٬]\d{3})+)"
_ROW = r"\s*(?:\|\s*)?" + r"\s*(?:\|\s*)?\s*".join([_AMOUNT] * 5)


@dataclass(frozen=True)
class BudgetYear:
    row: dict
    non_oil: int
    total: int
    oil: int

    def citation(self):
        return table_research.source(self.row, self.row["body"])


def extract(row):
    """Read only the table with four labeled quarters and an annual total."""
    body = norm(row["body"])
    heading = _HEADING.search(body)
    header = _COLUMNS.search(body, heading.end()) if heading else None
    if not heading or not header or header.start() - heading.end() > 100:
        return None
    year = int(heading[1])
    if str(row["year"]) != str(year) or "مليون ريال" not in body[heading.end() : header.end() + 55]:
        return None
    data = body[header.end() :]
    non_oil = re.search(r"الايرادات غير النفطية" + _ROW, data)
    if not non_oil:
        return None
    total = re.match(r"\s*(?:\|\s*)?الاجمالي" + _ROW, data[non_oil.end() :])
    if not total:
        return None

    def annual(match):
        values = [int(value.replace(",", "").replace("٬", "")) for value in match.groups()]
        return values[-1] if abs(sum(values[:-1]) - values[-1]) <= 2 else None

    non_oil_amount, total_amount = annual(non_oil), annual(total)
    if non_oil_amount is None or total_amount is None or not 0 < non_oil_amount < total_amount:
        return None
    oil = re.search(r"الايرادات النفطية" + _ROW, data[: non_oil.start()])
    # Some OCR exports detach the oil row. The other two rows establish its
    # value as the difference. A surviving oil row must reconcile to rounding.
    oil_amount = annual(oil) if oil else total_amount - non_oil_amount
    if oil_amount is None or abs(oil_amount + non_oil_amount - total_amount) > 1:
        return None
    return year, BudgetYear(row, non_oil_amount, total_amount, oil_amount)


def _find(years, report_id):
    year_terms = " OR ".join(f"{year}*" for year in years)
    search = f'"الايرادات الفعلية حتي الربع الرابع" AND "الايرادات غير النفطية" AND ({year_terms})'
    with library.database() as db:
        rows = db.execute(
            """
            SELECT p.doc,p.page,p.part,p.body,d.title,d.year,d.filename,d.source
            FROM terms JOIN passages p ON p.id=terms.rowid JOIN docs d ON p.doc=d.id
            WHERE terms MATCH ? AND d.published=1 AND instr(d.flags,'unpaged')=0
            AND p.page>0 AND d.source='وزارة المالية' AND (? IS NULL OR p.doc=?)
            ORDER BY (d.title LIKE '%للربع الرابع%') DESC, bm25(terms) LIMIT 80
        """,
            (search, report_id, report_id),
        )
        results = {}
        for row in rows:
            fact = extract(dict(row))
            research_flow.event(
                "fiscal_candidate",
                search=search,
                document=row["doc"],
                chunk=row["part"],
                page=row["page"],
                reason="verified_annual_totals" if fact else "unverified_table",
            )
            if fact:
                year, budget = fact
                if year in years:
                    results.setdefault(year, budget)
        return results


def _percent(numerator, denominator):
    return (Decimal(numerator) * 100 / Decimal(denominator)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def answer(question, language, report_id=None):
    q = norm(question)
    years = sorted({int(year) for year in _YEAR.findall(q)})
    if not 1 <= len(years) <= 2 or not re.search(r"(?:ال)?ايرادات", q):
        return None
    if not re.search(r"نفطي", q) or re.search(
        r"ربع|نصف|شهر|توقع|متوقع|الميزانية المعتمدة|شركة|ارامكو|سبب|لماذا|قطر|الكويت|الامارات|العراق|البحرين|عمان|مصر|عجز|مصروفات|نفقات|(?:نصيب|ل)لفرد|قيمة حقيقية",
        q,
    ):
        return None
    if research_flow.is_study(q) or language != "ar":
        return None
    share = bool(re.search(r"من اجمالي|من الاجمالي|من مجموع|حصة|مساهمة", q)) and "غير النفط" in q
    growth = len(years) == 2 and bool(re.search(r"نمو|تغير|قارن|مقارنة", q))
    if (
        len(years) == 1
        and not share
        and re.search(r"نمو|تغير|مقارنة|قارن|نسبة", q)
        or (len(years) == 2 and "غير النفط" not in q)
    ):
        return None
    results = _find(years, report_id)
    if not results:
        return None
    lines = ["بحسب بيانات وزارة المالية لكامل السنة، القيم بمليار ريال."]
    citations = []

    def billions(number):
        return f"{Decimal(number) / 1000:,.3f}"

    for year in years:
        item = results.get(year)
        if not item:
            lines.append(f"لم أجد قيمة سنوية متحققة لعام {year}.")
            continue
        citations.append(item.citation())
        ref = len(citations)
        if growth or (
            not share
            and re.search(r"(?:ال)?ايرادات غير النفطية", q)
            and not re.search(r"(?:ال)?ايرادات النفطية|(?:و|^)غير النفطية", q)
        ):
            lines.append(f"الإيرادات غير النفطية في {year} بلغت {billions(item.non_oil)} مليار ريال [{ref}].")
        elif share:
            lines.append(
                f"في {year}، بلغت الإيرادات غير النفطية {billions(item.non_oil)} مليار ريال من إجمالي {billions(item.total)} مليار ريال، أي {_percent(item.non_oil, item.total)}% من الإجمالي [{ref}]."
            )
        else:
            lines.append(
                f"في {year}، بلغت الإيرادات النفطية {billions(item.oil)} مليار ريال، وغير النفطية {billions(item.non_oil)} مليار ريال. بلغ الإجمالي {billions(item.total)} مليار ريال [{ref}]."
            )
    if growth and len(results) == 2:
        first, last = (results[year].non_oil for year in years)
        delta = last - first
        direction = "ارتفعت" if delta > 0 else "انخفضت" if delta < 0 else "استقرت"
        lines.append(
            f"{direction} الإيرادات غير النفطية بين السنتين، بفارق {billions(abs(delta))} مليار ريال ومعدل تغير {(_percent(delta, first)):+}% [1][2]."
        )
    research_flow.event("route", intent="verified_annual_budget_revenue")
    return table_research.result(lines, citations, language)
