"""Top-N answers computed from one published table, instead of a list composed by the model.

The items must be of the type that was asked (administrative regions or countries), come from the same
run of "name value" cells, and the words before that run must name the requested indicator. A ranking of
regions is only given when all thirteen are present.
"""
from dataclasses import dataclass
from decimal import Decimal
import re

from app.core import page_index, places
from app.core.claim_evidence import _SCALES

_COUNTS = {"ثلاث": 3, "ثلاثه": 3, "اربع": 4, "اربعه": 4, "خمس": 5, "خمسه": 5, "ست": 6, "سبع": 7, "ثمان": 8, "تسع": 9, "عشر": 10, "عشره": 10}
_ASK = re.compile(r"(?:اكثر|اعلي|اكبر|اهم)\s+(\d{1,2}|" + "|".join(_COUNTS) + r")\s+(?P<kind>مناطق|دول|جنسيات)(?!\w)")
_NOT_A_COUNT = re.compile(r"نسبه|معدل|نمو|كثافه|متوسط|نصيب|حصه|مقارن|بين عامي|مدن|مدينه|محافظ")
_CELL = re.compile(r"\s*[:：\-–]?\s*(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\d.,]*\d)\s*(مليون|مليار|الف)?(?!\w*[%٪])")
_UNITS = re.compile(r"\((?:ب)?(?:ال)?(الاف|الف|مليون|ملايين)\)")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_GAP = 60  # characters allowed between two cells of the same run


@dataclass(frozen=True)
class Item:
    name: str
    value: Decimal
    printed: str


@dataclass(frozen=True)
class Table:
    items: tuple[Item, ...]
    unit: str
    start: int


def requested(question: str) -> tuple[int, str] | None:
    text = places.plain(question)
    match = _ASK.search(text)
    if not match or _NOT_A_COUNT.search(text):
        return None
    count = int(match[1]) if match[1].isdigit() else _COUNTS[match[1]]
    if match["kind"] == "مناطق" and re.search(r"جغرافي|العالم", text):
        return None
    return (count, "region" if match["kind"] == "مناطق" else "country") if 2 <= count <= 10 else None


def tables(text: str, kind: str) -> list[Table]:
    """Runs of cells "name value" for places of one kind."""
    body = places.plain(text)
    found, run, last = [], [], None
    for start, end, key in (places.regions if kind == "region" else places.countries)(text):
        cell = _CELL.match(body, end)
        if not cell:
            continue
        value = Decimal(cell[1].replace(",", "")) * (_SCALES.get(cell[2], 1) if cell[2] else 1)
        if last is not None and start - last > _GAP:
            found.append(run)
            run = []
        run.append((start, Item(key, value, cell[1] + (f" {cell[2]}" if cell[2] else ""))))
        last = cell.end()
    output = []
    for cells in (*found, run):
        names = [item.name for _, item in cells]
        if len(cells) >= 3 and len(set(names)) == len(names):
            unit = _UNITS.search(body[max(0, cells[0][0] - 200):cells[0][0]])
            output.append(Table(tuple(item for _, item in cells), unit[1] if unit else "", cells[0][0]))
    return output


def _names_indicator(units, text: str, table: Table) -> bool:
    before = page_index.tokens(places.plain(text)[max(0, table.start - 260):table.start])
    where = page_index._positions(before)
    return all(page_index._hits(unit, before, where) for unit in units)


def _date_by_total(units, items) -> tuple[str, int, int, tuple] | None:
    """The year of an undated complete table: the one whose published total equals the sum of
    its rows. One part in a hundred thousand is allowed for a misprinted cell, and is reported."""
    total = sum(item.value for item in items)
    if total != total.to_integral_value() or total < 100_000:
        return None
    words = " ".join(" ".join(unit[-1]) for unit in units)
    for row in page_index.search(f"اجمالي عدد {words}", None, 30):
        for sentence in re.split(r"(?<=[.!؟])\s+", row["text"]):
            for match in re.finditer(r"\d{1,3}(?:,\d{3}){1,3}", sentence):
                published = int(match[0].replace(",", ""))
                before = set(_YEAR.findall(sentence[:match.start()]))
                if abs(published - total) * 100_000 <= total and len(before) == 1:
                    return before.pop(), int(total), published, (row, sentence)
    return None


_SPELLING = {"مكه المكرمه": "مكة المكرمة", "المنطقه الشرقيه": "المنطقة الشرقية", "المدينه المنوره": "المدينة المنورة", "حائل": "حائل",
             "الباحه": "الباحة", "الحدود الشماليه": "الحدود الشمالية", "الامارات": "الإمارات", "الاردن": "الأردن", "اندونيسيا": "إندونيسيا",
             "ايران": "إيران", "اثيوبيا": "إثيوبيا", "المانيا": "ألمانيا", "ايطاليا": "إيطاليا", "اسبانيا": "إسبانيا", "استراليا": "أستراليا",
             "الولايات المتحده": "الولايات المتحدة", "المملكه المتحده": "المملكة المتحدة", "كوريا الجنوبيه": "كوريا الجنوبية",
             "سنغافوره": "سنغافورة", "افغانستان": "أفغانستان", "جنوب افريقيا": "جنوب أفريقيا", "عمان": "عُمان"}


def answer(question: str, language: str, pool: int = 160) -> dict | None:
    """A verified ranking, or None when no complete table of the right type is found."""
    asked = requested(question)
    if not asked or not page_index.ready():
        return None
    count, kind = asked
    query = page_index.Query(question)
    skip = {stem for word in ("مناطق", "منطقة", "دول", "ادارية", "جنسيات", "السعودية", "المملكة") for stem in page_index.tokens(word)}
    units = [unit for unit in query.units if not any(set(phrase) <= skip for phrase in unit)]
    if not units:
        return None
    best = None
    for position, row in enumerate(page_index.search(question, None, pool)):
        body = row["text"]
        if query.years and not any(year in f"{row['document_title']} {body}" for year in query.years):
            continue
        # A chart may be split by group ("Gulf", "Asia"): runs of one page and unit belong together.
        runs = tables(body, kind)
        if not runs or not _names_indicator(units, f"{body}", runs[0]):
            continue
        merged = {item.name: item for run in runs for item in run.items}
        if len(merged) != sum(len(run.items) for run in runs):
            continue  # the same place twice: two different measures
        if kind == "country":
            merged.pop(places.SAUDI, None)
        if len(merged) < count or (kind == "region" and len(merged) != len(places.REGIONS)):
            continue
        key = (len(merged), -position)
        if best is None or key > best[0]:
            best = (key, row, sorted(merged.values(), key=lambda item: -item.value), runs[0].unit)
    if not best:
        return None
    _, row, items, unit = best
    ar = language == "ar"
    # " · 2025" is the catalogue year of the edition, which says nothing about the year of the data.
    years = _YEAR.findall(row["document_title"].split(" · ")[0])
    dated_by = None if years or kind != "region" else _date_by_total(units, items)
    scale = {"الاف": "ألف", "الف": "ألف", "مليون": "مليون", "ملايين": "مليون"}.get(unit, "")
    lines = [f"{index}. {_SPELLING.get(item.name, item.name)}: {item.printed}{f' {scale}' if scale else ''} [1]"
             for index, item in enumerate(items[:count], 1)]
    scope = (f"محسوب من جدول يضم المناطق الإدارية الـ{len(items)} كلها" if kind == "region" else
             f"محسوب من {len(items)} دولة واردة في الجدول نفسه") if ar else f"Ranked from all {len(items)} entries of the same table"
    if dated_by:
        year, total, published, dating = dated_by
        gap = abs(total - published)
        dated = (f"، ومجموعها يطابق إجمالي {year} المنشور {published:,} [2]" if ar else f"; their sum matches the total published for {year}, {published:,} [2]")
        dated += (f" بفارق {gap:,} فقط." if ar else f", within {gap:,}.") if gap else "."
    elif years:
        dated = f"، والفترة بحسب عنوان التقرير {years[-1]}." if ar else f"; period per the report title: {years[-1]}."
    else:
        dated = "، ولا يذكر المصدر سنة البيانات في الصفحة نفسها." if ar else "; the page does not state the year of the data."
    heading = f"أعلى {count} بالترتيب:" if ar else f"Top {count}:"
    page = row.get("source_page")

    def cited(found, snippet):
        return dict(document_id=found["document_id"], document_name=found["document_name"], document_title=found["document_title"],
                    publisher=found.get("publisher"), edition_year=found.get("edition_year"), chunk_index=found["chunk_index"],
                    page=found.get("source_page"), snippet=snippet[:420], language="ar", score=1.0)

    sources = [cited(row, "، ".join(f"{_SPELLING.get(item.name, item.name)} {item.printed}" for item in items))]
    references = [f"[1] {row['document_title']}" + (f" — ص. {page}" if page else "")]
    if dated_by:
        sources.append(cited(dating[0], dating[1]))
        references.append(f"[2] {dating[0]['document_title']}" + (f" — ص. {dating[0]['source_page']}" if dating[0].get("source_page") else ""))
    return dict(answer="\n".join([heading, *lines, "", scope + dated, *references]),
                sources=sources, all_contexts=sources, language=language, model=None, usage={})

