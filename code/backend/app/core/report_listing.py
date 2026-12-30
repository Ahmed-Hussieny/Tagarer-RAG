"""Answer "latest N reports about X" from the catalog, never from report text."""
from dataclasses import dataclass
import re

from app.core import library_store as library, page_index
from app.core.report_library import norm

_COUNT = {"ثلاثه": 3, "ثلاث": 3, "اربعه": 4, "اربع": 4, "خمسه": 5, "خمس": 5, "سته": 6, "ست": 6, "سبعه": 7, "سبع": 7,
          "ثمانيه": 8, "تسعه": 9, "عشره": 10, "عشر": 10, "three": 3, "four": 4, "five": 5, "ten": 10}
_REQUEST = re.compile(
    # The request must open with the list itself: "كم ... وفق احدث تقارير" asks for a figure.
    r"^(?:(?:ابحث|اعرض|اذكر|هات|اريد|عايز|وريني|اعطني|ما هي|ما|ايه|لي|عن|list|show|find|give|me|what|are|the)\s+){0,4}"
    r"(?:احدث|اخر|latest|most recent)\s+(?:(?P<count>\d{1,2}|" + "|".join(_COUNT) + r")\s+)?"
    r"(?P<kind>تقارير|نشرات|اصدارات|منشورات|reports|publications|bulletins)(?!\w)(?P<rest>.*)$")
_NOISE = frozenset(page_index.stem(word) for word in norm(
    "صادرة صادر الصادرة عن من حول بشأن بخصوص في مجال موضوع التي أصدرتها نشرتها issued published by from about on the of").split())
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_PART = (("الرابع", 4), ("الثالث", 3), ("الثاني", 2), ("الاول", 1))


@dataclass(frozen=True)
class Request:
    count: int
    topic: str
    publisher: str


def parse(question: str) -> Request | None:
    match = _REQUEST.search(norm(question).replace("ة", "ه").strip(" ؟?!."))
    if not match or not library.DEFAULT.is_file():
        return None
    raw = match["count"] or "5"
    count = int(raw) if raw.isdigit() else _COUNT[raw]
    rest = match["rest"]
    with library.database() as db:
        names = [row[0] for row in db.execute("SELECT DISTINCT source FROM docs WHERE published=1 AND source<>''")]
    publisher = max((name for name in names if norm(name).replace("ة", "ه") in rest), key=len, default="")
    if publisher:
        rest = rest.replace(norm(publisher).replace("ة", "ه"), " ")
    topic = " ".join(word for word in rest.split()
                     if page_index.stem(word) not in _NOISE and page_index.stem(word) not in page_index.FILLER)
    return Request(max(1, min(count, 10)), topic, publisher) if topic or publisher else None


def _recency(title: str, year: str) -> tuple[int, int]:
    years = [int(item) for item in _YEAR.findall(norm(title))] or ([int(year)] if str(year).isdigit() else [0])
    quarter = re.search(r"ربع (\w+)", norm(title))
    return max(years), next((value for word, value in _PART if quarter and quarter[1] == word), 0)


def answer(question: str, language: str) -> dict | None:
    request = parse(question)
    if not request:
        return None
    with library.database() as db:
        rows = [dict(row) for row in db.execute(
            "SELECT id,filename,title,year,source FROM docs WHERE published=1")]
    # Known phrases ("سوق العمل") stay whole, and either language matches.
    units = page_index.Query(request.topic).units if request.topic else []
    matched, seen = [], set()
    for row in rows:
        words = page_index.tokens(row["title"])
        where = page_index._positions(words)
        label = library.label(row)
        if all(page_index._hits(unit, words, where) for unit in units) and norm(label) not in seen:
            seen.add(norm(label))
            matched.append((_recency(row["title"], row["year"]), label, row))
    # Title order is only a tie-break, so the list is stable between requests.
    matched.sort(key=lambda item: (-item[0][0], -item[0][1], item[1]))
    own = [item for item in matched if request.publisher and item[2]["source"] == request.publisher]
    others = bool(request.publisher and not own and matched)
    chosen = (own or matched)[:request.count]
    if not chosen:
        return None
    ar = language == "ar"
    if others:
        heading = (f"لم أجد في المكتبة تقارير بهذا الموضوع في عنوانها من {request.publisher}. أحدث المتاح من جهات أخرى:" if ar else
                   f"The library has no report titled on this topic from {request.publisher}. The latest from other publishers:")
    else:
        heading = (f"أحدث {len(chosen)} من التقارير المطابقة في المكتبة، مرتبة بحسب الفترة المذكورة في العنوان:" if ar else
                   f"Latest {len(chosen)} matching reports in the library, ordered by the period in the title:")
        if len(chosen) < request.count:
            heading = (f"المتاح في المكتبة {len(chosen)} فقط من التقارير المطابقة:" if ar else
                       f"The library has only {len(chosen)} matching reports:")
    lines = [f"{index}. {label}" + (f" ({row['source']})" if row["source"] and (others or not request.publisher) else "")
             for index, (_, label, row) in enumerate(chosen, 1)]
    note = "قد تكون الجهة أصدرت تقارير أحدث غير مضافة إلى المكتبة." if ar else "The publisher may have newer reports that are not in the library."
    sources = [dict(document_id=row["id"], document_title=label, document_name=row["filename"], publisher=row["source"],
                    edition_year=row["year"], chunk_index=0, page=None, snippet="", language=language, scope="report", score=1.0)
               for _, label, row in chosen]
    return dict(answer="\n".join([heading, *lines, note]), sources=sources, all_contexts=sources,
                language=language, model=None, usage={})
