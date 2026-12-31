"""Disposable page-level search index over the published text library.

One FTS5 row per original PDF page: light-stemmed page text plus the report's
title, publisher and year. The reports database stays authoritative; this file
can be deleted or rebuilt at any time and is ignored when its revision differs.

Build:  python -m app.core.page_index [--corpus DIR] [--output FILE]
`--corpus` optionally points at the original TXT exports. Ingestion joins lines,
so table rows are lost in the library; the original line layout of table pages is
recovered from there, and only when the file hashes to the same report id.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
import zlib

from app.core import library_store as library
from app.core.report_library import BAD, END, PAGE, clean, decode, norm, parse

VERSION = 1
_WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
_GROUPED = re.compile(r"(?<=\d)[,٬](?=\d{3}(?!\d))")
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_LETTERS = str.maketrans("ةؤئ", "هوي")
_PREFIX = re.compile(r"^(?:وال|فال|بال|كال|ولل|لل|ال)(?=\w{3})")
_SUFFIX = re.compile(r"(?:يات|ات|ون|ين|ان|يه|ها|هم|ه|ي|ا)$")


def path() -> Path:
    override = os.getenv("PAGE_INDEX_PATH", "")
    return Path(override) if override else library.DEFAULT.with_name("pages.sqlite")


def enabled() -> bool:
    return os.getenv("PAGE_INDEX_RETRIEVAL", "").lower() in {"1", "true"} and path().is_file()


def ready() -> bool:
    """Enabled, present and built from the current publication."""
    if not enabled() or not library.DEFAULT.is_file():
        return False
    try:
        with library.database() as db:
            return _open(db) is not None
    except (sqlite3.Error, OSError):
        return False


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    """Strip the article and one common inflection. Never touches digits."""
    if word[0].isdigit():
        return word
    if "ء" <= word[0] <= "ي":
        word = _PREFIX.sub("", word.translate(_LETTERS))
        for _ in range(2):
            shorter = _SUFFIX.sub("", word)
            if len(shorter) < 3 or shorter == word:
                break
            word = shorter
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def tokens(text: str) -> list[str]:
    return [stem(word) for word in _WORD.findall(_GROUPED.sub("", norm(text)))]


# ---------------------------------------------------------------- query

# Bilingual statistical vocabulary. It widens nomination only; it holds no values.
_GLOSSARY = tuple(tuple(group.split("|")) for group in """
gdp|gross domestic product|الناتج المحلي الاجمالي|اجمالي الناتج المحلي|الناتج المحلي
inflation|التضخم|القياسي لاسعار المستهلك
consumer price|اسعار المستهلك|تكاليف المعيشة
unemployment|البطالة
employment|التوظيف|المشتغلين
employees|workers|العاملين|الموظفين|العمالة
compensation|wages|salaries|تعويضات|اجور|رواتب
labor|labour|workforce|القوى العاملة|سوق العمل
population|residents|السكان|نسمة
female|females|women|الاناث|النساء|المراة
male|males|men|الذكور|الرجال
sex|gender|النوع|الجنس
household|households|الاسر
housing|dwellings|المساكن|الاسكان|الوحدات السكنية
real estate|العقار|العقاري
health|الصحة|الصحية
hospital|hospitals|المستشفيات
doctors|physicians|الاطباء
nurses|nursing|الممرضين|التمريض
higher education|التعليم العالي|التعليم الجامعي
ownership|تملك|تمليك
mortgage|mortgages|التمويل العقاري|الرهن العقاري
education|التعليم
students|pupils|الطلاب
teachers|المعلمين
university|universities|الجامعات
tourism|السياحة
tourists|visitors|السياح|الزوار
inbound|الوافدة|القادمين
domestic|local|المحلية|المحليين
hotel|hotels|الفنادق|الفندقية
trade|التجارة|التبادل التجاري
exports|الصادرات
imports|الواردات
re exports|اعادة التصدير
industry|industrial|الصناعة|الصناعي
factories|المصانع
energy|الطاقة
electricity|الكهرباء
oil|petroleum|النفط|البترول
gas|الغاز
renewable|المتجددة
government|الحكومة|الحكومية
budget|الميزانية|الموازنة
revenue|revenues|الايرادات
expenditure|spending|expenses|الانفاق|المصروفات|النفقات
debt|الدين
deficit|العجز
surplus|الفائض
investment|الاستثمار
foreign direct investment|fdi|الاستثمار الاجنبي المباشر
inflows|التدفقات
assets|الاصول
deposits|الودائع
loans|القروض
interest|الفائدة
reserves|الاحتياطيات
insurance|التامين
bank|banks|البنوك|المصارف
company|companies|الشركات|المنشات
growth|النمو
rate|معدل
average|متوسط
total|الاجمالي|مجموع
share|percentage|نسبة|حصة
forecast|projected|expected|المتوقع|توقعات|يتوقع|تتوقع
target|المستهدف
actual|الفعلي
constant prices|real|الاسعار الثابتة|الحقيقي|الحقيقية
current prices|nominal|الاسعار الجارية|المحلي الاسمي|الاجمالي الاسمي|القيمة الاسمية
quarter|الربع
first|الاول
second|الثاني
third|الثالث
fourth|الرابع
half|النصف
annual|yearly|السنوي
saudi|saudi arabia|kingdom|السعودية|المملكة
gcc|gulf|مجلس التعاون|الخليج
arab|العربية
world|global|العالم|العالمية
youth|young|الشباب
elderly|older|المسنين|كبار السن
births|birth|المواليد
deaths|mortality|الوفيات
age|العمر|الاعمار
region|regions|المنطقة|المناطق
united states|america|الولايات المتحدة|امريكا
current account|الحساب الجاري|الميزان الجاري|ميزان المعاملات الجارية
bank account|bank accounts|حساب بنكي|حساب مصرفي|حسابات بنكية|حسابات مصرفية
volunteers|volunteering|المتطوعين|التطوع
unrwa|الاونروا
unicef|اليونيسف
unesco|اليونسكو
undp|برنامج الامم المتحدة الانمائي
unhcr|مفوضية اللاجئين
wfp|برنامج الاغذية العالمي
iom|منظمة الهجرة
imf|صندوق النقد الدولي
world bank|البنك الدولي
oecd|منظمة التعاون الاقتصادي والتنمية|منظمة التعاون والتنمية
opec|اوبك
""".strip().splitlines())
FILLER = frozenset(stem(word) for word in norm("""
كم ما ماذا هو هي هل من في على الى عن مع بين و او ان كان كانت بلغ بلغت يبلغ تبلغ وصل وصلت حسب وفق وفقا لدى خلال عام سنة لعام
مقارنة مقابل نهاية بداية بنهاية ببداية قيمة عدد التي الذي هذا هذه ذلك بعد قبل احدث اخر الاحصائيات تقرير التقرير تقارير صادر عنه فيه لديك مرحبا كيف اين متى قارن اذكر احسب اكثر اقل اعلى ادنى اكبر حيث ترتيب ابرز
اعد اعداد دراسة مدعومة مدعوما بالاحصائيات الرسمية رسمية منذ اطلاق تغير تغيرت يتغير تطور تطورت
ثلاث ثلاثة اربع اربعة خمس خمسة عشر عشرة most least highest lowest largest top
since study prepare supported official what was were is are the a an of in on at for to and or by from with how many much which did does do that this their its
according latest report reports find give me tell number value between during as
""").split())
# "Inflation" alone means consumer prices; wholesale tables use the same words.
_INFLATION, _WHOLESALE, _CONSUMER = (stem(word) for word in ("التضخم", "الجملة", "المستهلك"))
_CONTENTS = tuple(tuple(tokens(text)) for text in (
    "المحتويات", "قائمة الاشكال", "قائمة الجداول", "فهرس الاشكال", "فهرس الجداول", "فهرس المحتويات", "list of figures", "list of tables",
    "table of contents", "contents page"))
_ORDINALS = (("first", "الاول"), ("second", "الثاني"), ("third", "الثالث"), ("fourth", "الرابع"))
_QUARTER_WORD = re.compile(r"(?<!\w)q([1-4])(?!\w)")
_SINCE = re.compile(r"(?:منذ|since)\s+(?:(?:عام|سنه|العام|the year)\s+)?((?:19|20)\d\d)")
_LATEST = re.compile(r"احدث|اخر |الاخيره|latest|most recent")
_NUMERIC_ASK = re.compile(r"(?<!\w)(?:كم|نسبه|معدل|حجم|متوسط|عدد|اجمالي|قيمه|how m|percent|share|rate|total)")
_ISSUERS = re.compile(
    r"^(?:الهيئه العامه للاحصاء|تعداد السعوديه|البنك المركزي السعودي|وزاره |المركز الاحصائي لدول مجلس التعاون)"
)
_POOL = 260
_WEAK = 0.35  # share of pages above which a term cannot nominate on its own
# Reranking weights. A sweep on the development questions showed no sensitive weight.
_W = {"title": 0.8, "window": 0.9, "adjacent": 0.35, "year_body": 0.35, "year_title": 0.3, "no_number": 0.4, "wholesale": 0.6, "contents": 0.8}
# Multi-country aggregates are common words here, yet a national figure never answers them.
_AGGREGATE = {tuple(tokens(name)) for name in ("gcc", "مجلس التعاون", "world", "العالم")}


def _detach(word: str) -> str:
    """Drop one attached conjunction or preposition: بالقيمة, وعدد, لتكاليف."""
    if word[0] not in "وبلفك":
        return word
    # A short remainder must be a known word: بعام is "in the year", but بنك is not "ب + نك".
    return stem(word[1:]) if len(word) > 4 or word[1:] in _KNOWN else word


def _forms() -> dict[tuple[str, ...], tuple[tuple[str, ...], ...]]:
    table: dict[tuple[str, ...], list] = {}
    for group in _GLOSSARY:
        phrases = tuple(dict.fromkeys(tuple(tokens(item)) for item in group))
        for phrase in phrases:
            known = table.setdefault(phrase, [])
            known.extend(other for other in phrases if other not in known)
    return {key: tuple(value) for key, value in table.items()}


_SYNONYMS = _forms()
_KNOWN = FILLER | {phrase[0] for phrase in _SYNONYMS if len(phrase) == 1 and len(phrase[0]) > 2}
_LONGEST = max(map(len, _SYNONYMS))


class Query:
    """Content units of the question. Each unit is a set of equivalent stem phrases."""

    def __init__(self, question: str):
        arabic = bool(re.search("[ء-ي]", question))
        text = _QUARTER_WORD.sub(
            lambda m: "الربع " + _ORDINALS[int(m[1]) - 1][1] if arabic
            else "quarter " + _ORDINALS[int(m[1]) - 1][0], norm(question))
        words = tokens(text)
        plain = text.replace("ة", "ه")
        # "Since 2016" asks for the way up to today: the starting year alone must not decide.
        since = set(_SINCE.findall(plain))
        self.years = tuple(year for year in dict.fromkeys(_YEAR.findall(text)) if year not in since)
        self.consumer_prices = bool({_INFLATION, "inflation"} & set(words)) and not {_WHOLESALE, "wholesale"} & set(words)
        self.latest = bool(since or _LATEST.search(plain))
        self.numeric = bool(self.years or _NUMERIC_ASK.search(plain))
        self.units: list[tuple[tuple[str, ...], ...]] = []
        index = 0
        while index < len(words):
            for size in range(min(_LONGEST, len(words) - index), 0, -1):
                phrase = tuple(words[index:index + size])
                known = next((form for form in (phrase, (_detach(phrase[0]), *phrase[1:]))
                              if form in _SYNONYMS and (size > 1 or form[0] not in FILLER)), None)
                if known:
                    self._add(_SYNONYMS[known])
                    index += size
                    break
            else:
                word, bare = words[index], _detach(words[index])
                if (not {word, bare} & FILLER and word not in self.years and bare not in self.years
                        and (len(word) > 1 or word.isdigit())):
                    self._add(((word,),) if bare == word else ((word,), (bare,)))
                index += 1

    def _add(self, unit):
        if unit not in self.units:
            self.units.append(unit)


def _quote(phrase) -> str:
    return '"' + " ".join(phrase) + '"'


def _positions(words) -> dict[str, list[int]]:
    where: dict[str, list[int]] = {}
    for position, word in enumerate(words):
        where.setdefault(word, []).append(position)
    return where


def _hits(unit, words, where) -> list[int]:
    return [start for phrase in unit for start in where.get(phrase[0], ())
            if tuple(words[start:start + len(phrase)]) == phrase]


def _open(db) -> int | None:
    """Attach the index when it belongs to this exact publication; return its page count."""
    try:
        db.execute("ATTACH DATABASE ? AS pages", (path().resolve().as_uri() + "?mode=ro",))
        row = db.execute("SELECT m.pages FROM pages.meta m JOIN state s ON s.revision=m.revision"
                         " WHERE s.id=1 AND m.version=?", (VERSION,)).fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def _weights(db, query, total) -> list[tuple[float, int]]:
    weights = []
    for unit in query.units:
        frequency = 0
        for phrase in unit:
            counts = []
            for term in phrase:
                row = db.execute("SELECT n FROM pages.df WHERE term=?", (term,)).fetchone()
                counts.append(row[0] if row else 1)
            frequency += min(counts)
        weights.append((math.log((total + 1) / (min(frequency, total) + 0.5)), frequency))
    return weights


# ---------------------------------------------------------------- search

def _score(query, weights, words, title_words, title_years, issuer) -> tuple[float, float]:
    """Coverage weighted by rarity, plus the tightest passage around the matches."""
    where, title_where = _positions(words), _positions(title_words)
    everything = sum(weight for weight, _ in weights) or 1.0
    body = title = 0.0
    hits = []
    for number, (unit, (weight, _)) in enumerate(zip(query.units, weights, strict=True)):
        positions = _hits(unit, words, where)
        in_title = bool(_hits(unit, title_words, title_where))
        if positions:
            body += weight
            hits.extend((position, number, weight) for position in positions[:40])
        elif in_title:
            title += weight
        if positions and in_title:
            title += 0.25 * weight
    # Densest 60-token window: scattered mentions across a page are weak evidence.
    hits.sort()
    best, left = 0.0, 0
    for right in range(len(hits)):
        while hits[right][0] - hits[left][0] > 60:
            left += 1
        best = max(best, sum({number: weight for _, number, weight in hits[left:right + 1]}.values()))
    score = (body + _W["title"] * title + _W["window"] * best) / everything
    # Neighbouring question units that are also neighbours on the page ("third quarter").
    spots: dict[int, list[int]] = {}
    for position, number, _ in hits:
        spots.setdefault(number, []).append(position)
    adjacent = sum(
        any(0 < abs(b - a) <= 3 for a in spots.get(n, ()) for b in spots.get(n + 1, ()))
        for n in range(len(query.units) - 1))
    score += _W["adjacent"] * adjacent / max(1, len(query.units) - 1)
    if query.years:
        in_body = sum(year in where for year in query.years) / len(query.years)
        in_title = any(year in title_years for year in query.years)
        score += _W["year_body"] * in_body + (_W["year_title"] if in_title else 0)
        if not in_body and not in_title:
            score -= 0.5
    # A contents page repeats every title of the report and holds none of its figures.
    if any(tuple(words[start:start + len(phrase)]) == phrase for phrase in _CONTENTS for start in range(min(40, len(words)))):
        score -= _W["contents"]
    if query.consumer_prices:
        # "أسعار الجملة" / "لأسعار الجملة", but not "تجارة الجملة".
        priced = [after for before, after in zip(words, words[1:]) if before.endswith("اسعار")]
        wholesale = priced.count(_WHOLESALE) > priced.count(_CONSUMER)
    else:
        wholesale = False
    if wholesale:
        score -= _W["wholesale"]
    if query.numeric and sum(word[0].isdigit() and not _YEAR.fullmatch(word) for word in words) < 2:
        score -= _W["no_number"]
    if query.latest and title_years:
        score += 0.06 * max(-5, min(5, max(map(int, title_years)) - 2020))
    if issuer:
        score += 0.05
    return score, min(1.0, (body + title) / everything)


def search(question: str, report_id: str | None = None, limit: int = 10, *, trace: dict | None = None) -> list[dict]:
    """Rank original pages for one question. Returns [] when the index is missing or stale."""
    if not path().is_file() or not library.DEFAULT.is_file():
        return []
    query = Query(question)
    if not query.units:
        return []
    with library.database() as db:
        total = _open(db)
        if total is None:
            if trace is not None:
                trace["stale"] = True
            return []
        weights = _weights(db, query, total)
        strong = [unit for unit, (_, n) in zip(query.units, weights, strict=True) if n < _WEAK * total] or query.units
        any_of = " OR ".join(_quote(phrase) for unit in strong for phrase in unit)
        lanes = [(any_of, "bm25(ft,1.0,2.2)")]
        if query.years:
            years = " OR ".join(f'"{year}"' for year in query.years)
            lanes.append((f"({any_of}) AND ({years})", "bm25(ft,1.0,2.2)"))
        # The two rarest units must meet: common words otherwise flood long questions.
        rare = sorted(zip(query.units, weights, strict=True), key=lambda item: -item[1][0])[:2]
        if len(query.units) > 1:
            lanes.append((" AND ".join("(" + " OR ".join(map(_quote, unit)) + ")" for unit, _ in rare),
                          "bm25(ft,1.0,1.0)"))
        scope = "AND ft.rowid IN (SELECT id FROM pages.pg WHERE doc=:doc)" if report_id else ""
        pool: dict[int, float] = {}
        for expression, order in lanes:
            for position, row in enumerate(db.execute(
                f"SELECT ft.rowid FROM pages.ft WHERE ft MATCH :q {scope} ORDER BY {order} LIMIT :k",
                {"q": expression, "doc": report_id, "k": _POOL},
            )):
                pool[row[0]] = pool.get(row[0], 0.0) + 1 / (60 + position)
        ranked = _rerank(db, query, weights, pool)
        output, seen = [], set()
        for score, coverage, _, page, doc, text in ranked:
            fingerprint = " ".join(text.split())[:600]
            if fingerprint in seen:
                continue  # the same report is sometimes published twice
            seen.add(fingerprint)
            layout = db.execute("SELECT body FROM pages.layout WHERE doc=? AND page=?",
                                (page["doc"], page["page"])).fetchone()
            first = db.execute("SELECT part FROM passages WHERE id=?", (page["first"],)).fetchone()[0]
            output.append(dict(
                document_id=page["doc"], document_name=doc["filename"], document_title=library.label(doc),
                chunk_index=first, source_page=None if "unpaged" in (doc["flags"] or "") else page["page"],
                text=zlib.decompress(layout[0]).decode() if layout else text,
                retrieval_score=round(coverage, 4), rank_score=round(score, 4),
                publisher=doc["source"], edition_year=doc["year"], language="ar"))
            if len(output) >= limit:
                break
        if trace is not None:
            trace.update(units=[[" ".join(p) for p in unit] for unit in query.units], years=query.years,
                         pool=len(pool), order=[(item[3]["doc"], item[3]["page"], round(item[0], 3)) for item in ranked])
        return output


def _rerank(db, query, weights, pool) -> list[tuple]:
    ranked = []
    documents: dict[str, tuple | None] = {}
    for ident, fused in pool.items():
        page = db.execute("SELECT doc,page,first,last FROM pages.pg WHERE id=?", (ident,)).fetchone()
        if page["doc"] not in documents:
            doc = db.execute("SELECT title,year,source,filename,flags FROM docs WHERE id=? AND published=1",
                             (page["doc"],)).fetchone()
            documents[page["doc"]] = doc and (
                doc, tokens(f"{doc['title']} {doc['source'] or ''}"),
                {year for year in (*_YEAR.findall(norm(doc["title"])), doc["year"] or "") if year.isdigit()},
                bool(_ISSUERS.search(norm(doc["source"] or "").replace("ة", "ه"))))
        if documents[page["doc"]] is None:
            continue
        doc, title_words, title_years, issuer = documents[page["doc"]]
        text = _join(row[0] for row in db.execute(
            "SELECT body FROM passages WHERE id BETWEEN ? AND ? ORDER BY id", (page["first"], page["last"])))
        score, coverage = _score(query, weights, tokens(text), title_words, title_years, issuer)
        ranked.append((score + 2.0 * fused, coverage, ident, page, doc, text))
    ranked.sort(key=lambda item: (-item[0], item[2]))
    return ranked


def scope_gap(question: str, result: dict) -> list[str]:
    """Distinctive terms of the question that a direct answer never mentions.

    Structured extractors match an indicator and a year. A named country, company or
    programme that is absent from the answer, its quote and its source title means the
    figure belongs to another entity, so the caller should fall back to page search.
    """
    query = Query(question)
    with library.database() as db:
        total = _open(db)
        if total is None:
            return []
        weights = _weights(db, query, total)
    said = [result.get("answer") or ""]
    for source in result.get("sources") or []:
        said.extend(str(source.get(key) or "") for key in ("document_title", "publisher", "snippet"))
    words = tokens(" \n ".join(said))
    where = _positions(words)
    return [" ".join(unit[0]) for unit, (_, n) in zip(query.units, weights, strict=True)
            if (n < 0.12 * total or _AGGREGATE & set(unit)) and not _hits(unit, words, where)]


# ---------------------------------------------------------------- context

def merge(pages: list[dict], others: list[dict], limit: int, spare: list[dict] | tuple = ()) -> list[dict]:
    """Two index pages, then alternate with other lanes so private uploads keep their place.

    Older copies of the published reports search the same library as the index, so they never take a page's
    place: the best three follow the pages, and the caller gives them room of their own.

    spare: pages found by the exact-wording search. Up to two that the index missed follow in the same way, so
    they add evidence without taking the place of any page.
    """
    copies = [row for row in others if row.get("copy_of")][:3]
    others = [row for row in others if not row.get("copy_of")]
    order, rest = list(pages[:2]), pages[2:]
    for index in range(max(len(rest), len(others))):
        order.extend(others[index:index + 1])
        order.extend(rest[index:index + 1])
    unique, seen = [], set()

    def add(rows, most):
        for row in rows:
            key = (row["document_id"], row.get("source_page") or ("chunk", row["chunk_index"]))
            if key not in seen and len(unique) < most:
                seen.add(key)
                unique.append(row)

    add(order, limit)
    add(copies, limit + len(copies))
    pages_there = {(row["document_id"], row.get("source_page")) for row in unique}
    new = [dict(row, spare=True) for row in spare if (row["document_id"], row.get("source_page")) not in pages_there]
    add(new, len(unique) + 2)
    return unique


def _behind(row: dict) -> bool:
    return bool(row.get("copy_of") or row.get("spare"))


def shorten(rows: list[dict], limit: int) -> list[dict]:
    """The first `limit` rows, and after them the ones `merge` put last, which have room of their own."""
    return [*[row for row in rows if not _behind(row)][:limit], *[row for row in rows if _behind(row)][:5]]


def contexts(question: str, rows: list[dict], *, budget: int, count_tokens, copies: int = 0) -> list[dict]:
    """Fit the best pages in the budget by keeping the passage around the evidence.

    copies: tokens held back for the older report copies that `merge` puts last. Each page takes a share of what
    is left, so without them the last rows were cut to a few lines whatever they held.

    Table rows stay whole and keep their header row, so a value is never separated
    from its column. Text is only selected, never rewritten.
    """
    query = Query(question)
    with library.database() as db:
        total = _open(db)
        weights = _weights(db, query, total) if total else [(1.0, 0)] * len(query.units)
    ahead = [row for row in rows if not _behind(row)] if copies else rows
    behind = [row for row in rows if _behind(row)] if copies else []
    output, left = [], budget
    for index, row in enumerate([*ahead, *behind]):
        if index == len(ahead):
            left += copies
        overhead = 60 + count_tokens(str(row.get("document_title") or ""))
        # The first pages get the larger share; what they do not use moves down the list.
        waiting = len(rows if index >= len(ahead) else ahead) - index
        cap = max(int(left / min(waiting, 4)), 220) - overhead
        if left < overhead + 120:
            if index < len(ahead) and behind:
                continue
            break
        text = row.get("text") or ""
        size = count_tokens(text)
        if size > cap:
            unit = _UNIT.search(text)
            room = cap - 12 if unit else cap
            # Running text only: a table must keep its rows and header together.
            text = ("|" not in text and room < 0.45 * size and _spans(query, weights, text, room, count_tokens)
                    or _focus(query, weights, text, room, count_tokens))
            if unit and unit[0] not in text:
                text = f"{unit[0]} {text}"  # the table's unit is printed once, above the rows kept here
            size = count_tokens(text)
        if text:
            output.append(dict(row, text=text))
            left -= size + overhead
    return output


_UNIT = re.compile(
    r"\((?:القيم[ةه] )?(?:ب)?(?:ال)?(?:مليون|ملايين|مليار|مليارات|ألف|آلاف|الف|million|billion|thousand)s?(?: [^()\d]{1,25})?\)", re.IGNORECASE)


def _segments(text: str) -> list[str]:
    if "\n" in text:
        return [line for line in text.splitlines() if line.strip()]
    parts = []
    for sentence in re.split(r"(?<=[.!؟?؛])\s+", text):
        words = sentence.split()
        parts.extend(" ".join(words[i:i + 28]) for i in range(0, len(words), 28))
    return parts


def _spans(query, weights, text, cap, count_tokens) -> str:
    """For a small share of the budget: the best separate sentences, in page order, instead of one window."""
    parts = [part for part in re.split(r"(?<=[.!؟?؛])\s+|\n+", text) if part.strip()]
    ranked = []
    for position, part in enumerate(parts):
        words = tokens(part)
        where = _positions(words)
        units = {n for n, unit in enumerate(query.units) if _hits(unit, words, where)}
        numbers = any(word[0].isdigit() and not _YEAR.fullmatch(word) for word in words)
        if units and (numbers or not query.numeric):
            value = sum(weights[n][0] for n in units) + 1.5 * sum(year in where for year in query.years) + 0.6 * numbers
            ranked.append((value, position, count_tokens(part) + 2))
    chosen, used = [], 0
    for _value, position, size in sorted(ranked, key=lambda item: (-item[0], item[1])):
        if used + size <= cap:
            chosen.append(position)
            used += size
    return " … ".join(parts[position].strip() for position in sorted(chosen))


def _focus(query, weights, text, cap, count_tokens) -> str:
    parts = _segments(text)
    sizes = [count_tokens(part) + 1 for part in parts]
    gains = []
    for part in parts:
        words = tokens(part)
        where = _positions(words)
        gains.append(({n for n, unit in enumerate(query.units) if _hits(unit, words, where)},
                      sum(year in where for year in query.years),
                      any(word[0].isdigit() and not _YEAR.fullmatch(word) for word in words)))
    best, start, stop = -1.0, 0, 0
    for first in range(len(parts)):
        used, units, years, digits, last = 0, set(), 0, 0, first
        while last < len(parts) and used + sizes[last] <= cap:
            used += sizes[last]
            units |= gains[last][0]
            years = max(years, gains[last][1])
            digits += gains[last][2] and bool(gains[last][0])
            last += 1
        value = sum(weights[n][0] for n in units) + 1.5 * years + min(digits, 4) * 0.6
        if value > best + 1e-9:
            best, start, stop = value, first, last
    if stop == start:  # one oversized segment
        words = text.split()
        while words and count_tokens(" ".join(words)) > cap:
            words = words[:int(len(words) * 0.85)]
        return " ".join(words)
    picked = parts[start:stop]
    if "|" in parts[start] and start:
        top = start
        while top and "|" in parts[top - 1]:
            top -= 1
        header = parts[max(0, top - 1):top + 1] if top < start else parts[max(0, top - 1):top]
        room = cap - sum(count_tokens(line) + 1 for line in header)
        if header and room > 0:
            first = start
            while len(picked) > 1 and sum(count_tokens(line) + 1 for line in picked) > room:
                if gains[first + len(picked) - 1][0] and not gains[first][0]:
                    picked, first = picked[1:], first + 1
                else:
                    picked = picked[:-1]
            picked = [*header, *picked]
    return ("\n" if "\n" in text else " ").join(picked)


# ---------------------------------------------------------------- build

def _join(bodies) -> str:
    """Rebuild a page from passages that overlap by twenty words."""
    words: list[str] = []
    for body in bodies:
        incoming = body.split()
        words.extend(incoming[20:] if words[-20:] == incoming[:20] else incoming)
    return " ".join(words)


def _pages(db):
    current, bodies, first, last = None, [], 0, 0
    for pid, doc, page, body in db.execute(
        "SELECT p.id,p.doc,p.page,p.body FROM passages p JOIN docs d ON d.id=p.doc"
        " WHERE d.published=1 ORDER BY p.id"
    ):
        if (doc, page) != current:
            if current:
                yield (*current, first, last, _join(bodies))
            current, bodies, first = (doc, page), [], pid
        bodies.append(body)
        last = pid
    if current:
        yield (*current, first, last, _join(bodies))


def _layouts(corpus: Path, filename: str, ident: str) -> dict[int, str]:
    """Original line layout for pages with delimited tables, verified by report id."""
    source = corpus / filename
    if source.parent != corpus or not source.is_file():
        return {}
    data = source.read_bytes()
    try:
        if parse(data, filename)["id"] != ident:
            return {}
    except ValueError:
        return {}
    text, result = decode(data), {}
    marks = list(PAGE.finditer(text))
    for index, mark in enumerate(marks):
        raw = text[mark.end():marks[index + 1].start() if index + 1 < len(marks) else len(text)]
        end = END.search(raw)
        body = "\n".join(line.strip() for line in (raw[:end.start()] if end else raw).splitlines() if line.strip())
        page = int(mark[1])
        # parse() keeps the longest readable version of a repeated page; match it.
        if BAD.match(clean(body)) or len(clean(body)) <= len(clean(result.get(page, ""))):
            continue
        result[page] = body
    return {page: body for page, body in result.items()
            if sum(line.count("|") >= 2 for line in body.splitlines()) >= 2}


def build(corpus: Path | None = None, destination: Path | None = None) -> dict:
    dest = destination or path()
    handle, temporary = tempfile.mkstemp(dir=dest.parent, prefix=".pages-")
    os.close(handle)
    try:
        with library.database() as db, closing(sqlite3.connect(temporary)) as out:
            db.execute("BEGIN")
            revision = db.execute("SELECT revision FROM state WHERE id=1").fetchone()[0]
            out.executescript("""
            PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=MEMORY;
            CREATE TABLE meta(version INTEGER, revision TEXT, pages INTEGER);
            CREATE TABLE pg(id INTEGER PRIMARY KEY, doc TEXT, page INTEGER, first INTEGER, last INTEGER);
            CREATE TABLE layout(doc TEXT, page INTEGER, body BLOB, PRIMARY KEY(doc,page)) WITHOUT ROWID;
            CREATE VIRTUAL TABLE ft USING fts5(body, title, content='', detail=full);
            """)
            titles = {}
            for ident, title, year, source, filename in db.execute(
                "SELECT id,title,year,source,filename FROM docs WHERE published=1"
            ).fetchall():
                titles[ident] = " ".join(tokens(f"{title} {source or ''} {year or ''}"))
                if corpus:
                    out.executemany("INSERT INTO layout VALUES(?,?,?)", [
                        (ident, page, zlib.compress(body.encode(), 6))
                        for page, body in _layouts(corpus, filename, ident).items()
                    ])
            count = 0
            for doc, page, first, last, text in _pages(db):
                count += 1
                out.execute("INSERT INTO pg VALUES(?,?,?,?,?)", (count, doc, page, first, last))
                out.execute("INSERT INTO ft(rowid,body,title) VALUES(?,?,?)",
                            (count, " ".join(tokens(text)), titles[doc]))
            out.executescript("""
            CREATE INDEX pg_doc ON pg(doc,page);
            INSERT INTO ft(ft) VALUES('optimize');
            CREATE VIRTUAL TABLE temp.v USING fts5vocab('main','ft','row');
            CREATE TABLE df(term TEXT PRIMARY KEY, n INTEGER) WITHOUT ROWID;
            INSERT INTO df SELECT term,doc FROM temp.v WHERE doc>1;
            """)
            out.execute("INSERT INTO meta VALUES(?,?,?)", (VERSION, revision, count))
            out.commit()
            layouts = out.execute("SELECT count(*) FROM layout").fetchone()[0]
            if out.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise RuntimeError("Invalid page index")
        if library.version() != revision:
            raise RuntimeError("Publication changed during the build; run it again")
        Path(temporary).replace(dest)
        return {"pages": count, "table_layouts": layouts, "revision": revision}
    finally:
        Path(temporary).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    started = time.time()
    print(build(options.corpus, options.output), f"{time.time() - started:.0f}s")
