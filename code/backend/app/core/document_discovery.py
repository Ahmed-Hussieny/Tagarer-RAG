"""Find published reports by title or by evidence about a supported topic."""

import re

from app.core import library_store as library, research_flow, table_research
from app.core.report_library import norm

_TITLE = re.compile(
    r"^(?:ابحث عن|اعثر علي|اين اجد|اريد رابط|find|locate)\s+(?:(?:ال)?تقرير|(?:the )?report)\s+(.+)$"
)
_LATEST = re.compile(r"^ما احدث (?:ثلاثة|ثلاث|3) تقارير.*الناتج المحلي")
_YEAR = re.compile(r"20\d{2}")
_GDP = re.compile(r"الناتج المحلي الاجمالي|اجمالي الناتج المحلي")


def _source(row, *, page=None, part=0, snippet=""):
    source = dict(
        document_id=row["id"],
        document_name=row["filename"],
        document_title=row["title"],
        chunk_index=part,
        page=page,
        publisher=row["source"],
        edition_year=row["year"],
        snippet=snippet,
        language="ar",
    )
    if page is None:
        source["scope"] = "report"
    return source


def _find_title(title):
    terms = [
        word
        for word in re.findall(r"\w+", title)
        if word not in {"التقرير", "تقرير", "السنوي", "عام", "لعام", "سنة", "في"}
    ]
    if not terms:
        return []
    topic = " ".join(word for word in terms if not _YEAR.search(word))
    predicates = " AND ".join("instr(norm_title,?)>0" for _ in terms)
    with library.database() as db:
        rows = db.execute(
            f"SELECT id,filename,title,source,year FROM docs WHERE published=1 AND {predicates} "
            "ORDER BY (instr(title,?)>0) DESC, year DESC, length(title), id LIMIT 20",
            (*terms, topic),
        )
        candidates = list(rows)
        exact = [row for row in candidates if topic and topic in norm(row["title"])]
        return [_source(row) for row in (exact or candidates)[:5]]


def _latest_gdp():
    # Catalog years are the only generally populated publication metadata.
    # Require actual topic evidence on a numbered page, and deduplicate editions.
    search = '("الناتج المحلي الاجمالي" OR "اجمالي الناتج المحلي") AND (المملكة OR السعودية OR السعودي)'
    sources = {}
    with library.database() as db:
        rows = db.execute(
            """
            SELECT d.id,d.filename,d.title,d.source,d.year,p.page,p.part,p.body
            FROM terms JOIN passages p ON p.id=terms.rowid JOIN docs d ON d.id=p.doc
            WHERE terms MATCH ? AND d.published=1 AND p.page>0 AND instr(d.flags,'unpaged')=0
              AND d.year GLOB '20[0-9][0-9]'
            ORDER BY d.year DESC,
                CASE WHEN d.source IN ('الهيئة العامة للإحصاء','البنك المركزي السعودي','وزارة الاقتصاد والتخطيط','وزارة المالية')
                THEN 0 ELSE 1 END, bm25(terms), d.id LIMIT 350
        """,
            (search,),
        )
        for row in rows:
            key = norm(row["title"]), norm(row["source"] or "")
            if key in sources:
                continue
            # Exclude sector-only mentions and targets expressed as a share of GDP.
            label = norm(row["title"])
            if not re.search(r"الاقتصاد|الاقتصادي|الناتج المحلي|الميزانية|اقتصادية|الاستقرار المالي", label):
                continue
            body = norm(row["body"])
            for match in _GDP.finditer(body):
                window = body[max(0, match.start() - 100) : match.end() + 115]
                if (
                    re.search(r"المملكة|السعودي", window)
                    and re.search(r"\d\s*(?:[%٪]|في المئة|بالمئة|مليار|مليون)", window)
                    and not re.search(r"العالمي|الامارات|دول المجلس", window)
                ):
                    sources[key] = _source(row, page=row["page"], part=row["part"], snippet=row["body"])
                    break
            if len(sources) == 3:
                break
    research_flow.event(
        "retrieved",
        lane="published_report_topic",
        search=search,
        passages=[research_flow.identify(row) for row in sources.values()],
    )
    return list(sources.values())


def answer(question, language):
    q = norm(question).strip(" ؟?!.،")
    title = _TITLE.match(q)
    latest = _LATEST.match(q)
    if not library.DEFAULT.is_file() or not (title or latest):
        return None
    sources = _find_title(title[1]) if title else _latest_gdp()
    research_flow.event("route", intent="published_document_search")
    if not sources:
        research_flow.event("abstained", reason="no_matching_published_document")
        return table_research.result(
            [
                "لم أجد تقريرًا منشورًا يطابق طلب البحث."
                if language == "ar"
                else "No matching published report was found."
            ],
            [],
            language,
        )
    if latest:
        lead = "هذه أحدث التقارير التي أمكن توثيق موضوعها، مرتبة بحسب سنة الإصدار في الفهرس. يوم وشهر الإصدار غير متاحين هنا لترتيب التقارير داخل السنة نفسها."
    else:
        lead = "وجدت في المكتبة التقرير التالي." if len(sources) == 1 else "وجدت التقارير التالية في المكتبة."
        if language != "ar":
            lead = "Matching reports in the library."
    return table_research.result([lead], sources, language)
