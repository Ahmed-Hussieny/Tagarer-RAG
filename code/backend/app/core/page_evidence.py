"""Bounded, bilingual document and page retrieval over the existing library."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import os
import re
import sqlite3
import time

from app.core import library_store as library
from app.core.report_library import norm

# Search vocabulary only. A match nominates evidence and cannot supply a value.
_ALIASES = {
    "gdp": ("gdp", "gross domestic product", "الناتج المحلي الاجمالي"),
    "nominal": ("nominal", "current prices", "الاسعار الجارية", "الاسعار الحاليه"),
    "real": ("real", "constant prices", "chain linking", "الاسعار الثابتة", "السلاسل المتحركة", "الحقيقي"),
    "inflation": ("inflation", "التضخم"),
    "cpi": ("cpi", "consumer price index", "الرقم القياسي لاسعار المستهلك", "اسعار المستهلك"),
    "labor": ("labor force", "labour force", "workforce", "القوى العاملة", "سوق العمل"),
    "unemployment": ("unemployment", "البطالة"),
    "employment": ("employment", "التوظيف", "المشتغلين"),
    "population": ("population", "residents", "السكان", "نسمة"),
    "housing": ("housing", "residential", "الاسكان", "السكني", "المساكن"),
    "ownership": ("homeownership", "home ownership", "تملك", "ملكية المساكن"),
    "health": ("healthcare", "health", "الصحة", "الرعاية الصحية"),
    "school": ("school", "schools", "المدرسة", "المدارس", "التعليم المدرسي"),
    "education": ("education", "التعليم", "التربوي"),
    "learning": ("learning", "التعلم", "التربية"),
    "pupils": ("pupils", "students", "enrollment", "enrolment", "الطلبة", "الطلاب", "طالب", "طالبا"),
    "company": ("company", "الشركة"),
    "national": ("national", "الوطنية", "الوطني"),
    "investment": ("investment", "الاستثمار", "الاستثمارات"),
    "tourism": ("tourism", "tourists", "السياحة", "السياح"),
    "trade": ("trade", "التجارة"),
    "exports": ("exports", "صادرات", "الصادرات"),
    "imports": ("imports", "واردات", "الواردات"),
    "reexports": ("re exports", "reexports", "re exported", "اعادة التصدير", "المعاد تصديرها", "المعاد تصديره"),
    "intragroup": ("intra gcc", "intra gulf", "السلع البينية", "التجارة البينية"),
    "energy": ("energy", "الطاقة"),
    "oil": ("oil", "النفط", "النفطي", "النفطية"),
    "non_oil": ("non oil", "غير النفطية", "غير النفطي", "غير النفط"),
    "government": ("government", "public finance", "الحكومة", "الحكومية", "المالية العامة"),
    "budget": ("budget", "الميزانية", "الموازنة"),
    "revenue": ("revenue", "revenues", "الايرادات", "ايراد", "الايراد"),
    "expenditure": ("expenditure", "spending", "الانفاق", "المصروفات", "النفقات"),
    "actual": ("actual", "actuals", "فعلي", "الفعلي", "الفعلية", "فعليا"),
    "forecast": ("forecast", "forecasts", "projection", "projected", "متوقع", "التوقعات"),
    "target": ("target", "targets", "المستهدف", "المستهدفات"),
    "total": ("total", "overall", "اجمالي", "الاجمالي", "مجموع"),
    "share": ("share", "percentage", "نسبة", "حصة", "مساهمة"),
    "saudi": ("saudi", "saudi arabia", "السعودية", "السعودي", "المملكة العربية السعودية", "المملكة"),
    "gcc": ("gcc", "gulf cooperation council", "مجلس التعاون", "دول الخليج"),
    "annual": ("annual", "full year", "سنوي", "سنويا", "السنوي", "العام المالي", "كامل السنة"),
    "quarter": ("quarter", "quarterly", "الربع", "ربعي"),
    "usd": ("usd", "us dollar", "us dollars", "دولار", "دولار امريكي"),
    "sar": ("sar", "riyals", "riyal", "ريال", "ريال سعودي"),
    "million": ("million", "مليون"),
    "billion": ("billion", "مليار"),
    "thousand": ("thousand", "الف"),
}
_STOP = frozenset(
    "what was were where when how many which the for in of from or and a by is to as did does this latest give "
    "according reported report bulletin calculate compare between find published year rate any number during "
    "كم ما كيف ما هي هل هلما عن من في على الي ماذا بلغت بلغ كانت خلال لعام عام حسب تقرير التقارير التقرير "
    "احسب قارن وفق وفقا نسبه قيمة وصل وصلت بحسب ابحث اذكر جديد احدث".split()
)
_METADATA = {"quarter", "annual", "usd", "sar", "million", "billion", "thousand", "total", "share"}
_SCOPE = {"saudi", "gcc", "government", "actual", "forecast", "target"}
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_ACADEMIC = re.compile(r"((?:19|20)\d{2})\s*[/–-]\s*(\d{2}|(?:19|20)\d{2})(?!\d)")
_QUARTER = re.compile(r"\bq([1-4])\b|(?:quarter|ربع)\s+(first|second|third|fourth|اول|ثاني|ثالث|رابع)|\b(first|second|third|fourth) quarter")
_QUARTERS = dict(zip(("first","second","third","fourth","اول","ثاني","ثالث","رابع"), (1,2,3,4,1,2,3,4), strict=True))
_NUM = re.compile(r"\d")
_MAX_PAGE_CHARS = 3600
_MAX_REPORTS = 10
_MAX_LOCAL_CHUNKS = 1650
_FTS_LIMIT = 95
_DOCUMENT_TOPICS = {
    "reexports": ("trade",), "exports": ("trade",), "imports": ("trade",),
    "cpi": ("inflation",), "non_oil": ("revenue", "budget"),
    "revenue": ("budget", "government"), "expenditure": ("budget", "government"),
    "pupils": ("education", "school"), "ownership": ("housing",),
    "unemployment": ("labor",), "employment": ("labor",),
}
_PERIOD_SPAN = re.compile(r"(?:19|20)\d{2}\s*[/–-]\s*(?:19|20)?\d{2}(?!\d)")
_FULL_YEAR = re.compile(
    r"خلال (?:عام|السنة|العام) |(?:للعام|لسنة|لعام|العام المالي|السنة المالية) (?:19|20)\d{2}|"
    r"annual average|annual rate|full.year|(?:fiscal|calendar) year|average .*? in (?:19|20)\d{2}"
)


def _plain(value):
    cleaned = re.sub(r"\bوغير\s+", " غير ", norm(value or ""))
    words = re.findall(r"[^\W_]+", cleaned)
    return " ".join(re.sub(r"^(?:[وبفل])?ال(?=\w{3})", "", word) for word in words)


_NORMALIZED = {_plain(phrase): group for group, aliases in _ALIASES.items() for phrase in aliases}
_PHRASES = re.compile(r"(?<!\w)(?:" + "|".join(
    re.escape(phrase) for phrase in sorted(_NORMALIZED, key=len, reverse=True)
) + r")(?!\w)")


def _concepts(value):
    text = _plain(value)
    # Preserve two overlapping indicators in constructs like intra-GCC re-exports.
    return set(_PHRASES.sub(lambda match: _NORMALIZED[match[0]], text).split())


def _years(text):
    value = norm(text)
    result = set(_YEAR.findall(value))
    for match in _ACADEMIC.finditer(value):
        result.add(match[1][:2] + match[2] if len(match[2]) == 2 else match[2])
    return result


def _quarter(text):
    value = _QUARTER.search(_plain(text))
    if value:
        return int(value[1]) if value[1] else _QUARTERS[value[2] or value[3]]
    return None


@dataclass(frozen=True)
class Plan:
    question: str
    terms: tuple[str, ...]
    years: frozenset[str]
    quarter: int | None
    annual: bool
    latest: bool
    quantitative: bool
    calculation: bool
    quoted: tuple[str, ...]

    @property
    def indicators(self):
        return tuple(term for term in self.terms if term not in _SCOPE | _METADATA)

    @property
    def explicitly_scoped_terms(self):
        return {"nominal", "real", "non_oil", "intragroup", "cpi", "reexports", "pupils"} & set(self.terms)


def plan(question):
    raw = _plain(question)
    sequence = _PHRASES.sub(lambda match: _NORMALIZED[match[0]], raw).split()
    terms = tuple(dict.fromkeys(term for term in sequence
                                if len(term) >= 3 and term not in _STOP and not term.isdigit()))[:18]
    return Plan(question, terms, frozenset(_years(question)), _quarter(question),
                "annual" in terms, bool(re.search(r"احدث|الاخير|latest|most recent", raw)),
                bool(re.search(r"\b(?:كم|احسب|قارن|نسبه|how many|what was|what share|calculate|compare|rate|amount)\b", raw)
                     or _years(question) and set(terms).intersection(_ALIASES)),
                bool(re.search(r"احسب|calculate|\bwhat share\b|نسبه.*(?:من|اجمالي)", raw)),
                tuple(_plain(term) for term in re.findall(r'[«"]([^»"]{2,100})[»"]', question)[:2]))


def enabled():
    return os.getenv("PAGE_EVIDENCE_RETRIEVAL", "").lower() in {"1", "true"}


@lru_cache(maxsize=12000)
def _title_features(title, publisher):
    return _concepts(title) | _concepts(publisher), _years(title), _quarter(title)


def _title_score(query, row):
    title = row.get("document_title") or ""
    features, years, quarter = _title_features(title, row.get("publisher") or "")
    known = set(query.indicators) & features
    edition = str(row.get("edition_year") or "")
    parent_topics = {parent for term in query.terms for parent in _DOCUMENT_TOPICS.get(term, ())}
    topics = parent_topics & features
    if not known and not topics:
        return 0.0
    date_bonus = 1.2 if query.years.intersection(years | {edition}) else 0
    time_hint = 0.8 if query.quarter is not None and query.quarter == quarter else 0
    # Titles may be broad, but both a named organization and a period are stronger priors.
    return sum(1.8 if term in query.explicitly_scoped_terms else 1.0 for term in known) + date_bonus + time_hint + 1.4 * len(topics)


def _score(query, row):
    body = row.get("text") or ""
    features = _concepts(body)
    known = set(query.indicators) & features
    years = _years(body)
    hit_period = query.years & years
    observation_number = bool(_NUM.search(_YEAR.sub("", norm(body))))
    score = sum(2.8 if term in query.explicitly_scoped_terms else 1.3 for term in known)
    score += min(6.5, 0.95 * _title_score(query, row))
    if query.years:
        score += 4 * len(hit_period) - (4 if not hit_period else 0)
    if query.quarter:
        quarter = _quarter(body)
        score += 1.6 if query.quarter == quarter else -2.5 if quarter else 0
    if query.annual:
        annual_period = "annual" in features or bool(_FULL_YEAR.search(norm(body)))
        score += 2.2 if annual_period else -3 if "quarter" in features else 0
        score += 1.6 if query.years.intersection(_years(row.get("document_title") or "")) and _quarter(row.get("document_title")) == 4 else 0
    if _PERIOD_SPAN.search(query.question) and len(hit_period) > 1:
        score += 2.5 if any(query.years <= _years(span[0]) for span in _PERIOD_SPAN.finditer(norm(body))) else 0
    if query.calculation and "share" in query.terms and {"total", "share"} & features:
        score += 1.35
    if "nominal" in query.terms and "real" in features and "nominal" not in features:
        score -= 4
    if "real" in query.terms and "nominal" in features and "real" not in features:
        score -= 4
    if "actual" in query.terms and "forecast" in features and "actual" not in features:
        score -= 4
    score += 0.7 * len(set(query.terms) & features & _METADATA)
    score += 0.8 * len(set(query.terms) & features & _SCOPE)
    if query.quantitative and observation_number:
        score += 1.1
    for phrase in query.quoted:
        if phrase in _plain(body):
            score += 2.8
    if query.latest:
        current_year = date.today().year
        last_observed = max((int(year) for year in years if int(year) <= current_year), default=0)
        score += max(0.0, 2.5 - .4 * (current_year - last_observed))
    missing = query.explicitly_scoped_terms - features
    match = bool(known and (not query.years or hit_period) and (not query.quantitative or observation_number))
    return score, match and not missing


def rank_passages(question, rows, limit=8):
    """Rerank authorized rows and dedupe by the original page when it is known."""
    return _rank(plan(question), rows, limit)


def _rank(query, rows, limit):
    pages = {}
    for row in rows:
        score, sufficient = _score(query, row)
        key = (row["document_id"], row.get("source_page") or ("chunk", row["chunk_index"]))
        if not row.get("text") or key in pages and pages[key][0] >= score:
            continue
        pages[key] = (score, dict(row, evidence_candidate=sufficient))
    return [row for _, row in sorted(pages.values(), key=lambda pair: pair[0], reverse=True)[:limit]]


def prioritize(aligned, candidates, fallback, limit):
    """Reserve verified facets and at most two page candidates before legacy results."""
    reserve = [row for row in candidates if row.get("source_page") and row.get("evidence_candidate")][:2]
    if not reserve:
        return fallback[:limit]
    combined = {}
    for row in [*aligned, *reserve, *fallback]:
        key = (row["document_id"], row.get("source_page") or ("chunk", row["chunk_index"]))
        combined.setdefault(key, row)
    return list(combined.values())[:limit]


def _fts_expression(terms):
    alternatives = []
    for concept in terms:
        aliases = _ALIASES.get(concept, (concept,))
        forms = set()
        for alias in aliases:
            clean = " ".join(re.findall(r"[^\W_]+", norm(alias)))
            if not clean:
                continue
            forms.add(f'"{clean}"*')
            if re.search("[ء-ي]", clean) and " " not in clean and not clean.startswith("ال"):
                forms.add(f'"ال{clean}"*')
        if forms:
            alternatives.append("(" + " OR ".join(sorted(forms)) + ")")
    return alternatives


def _stitch(chunks):
    """Join only excerpts from the same page. Preserve order and exact labels."""
    text = ""
    for chunk in chunks:
        next_text = chunk["body"]
        max_overlap = min(len(text), len(next_text), 650)
        overlap = next((size for size in range(max_overlap, 5, -1)
                        if text.endswith(next_text[:size])), 0)
        if not overlap:
            words = next_text.split()
            tail = text.split()[-24:]
            overlapping_words = next((size for size in range(min(len(words),len(tail)), 1, -1)
                                      if words[:size] == tail[-size:]), 0)
            next_text = " ".join(words[overlapping_words:])
        text = (text + ("" if overlap else "\n") + next_text[overlap:]).strip()
    return text


def search(question, report_id=None, *, limit=8, trace=None):
    """Catalog → candidate pages → same-page evidence, with a fixed search budget."""
    if not library.DEFAULT.is_file():
        return []
    query = plan(question)
    if not query.indicators:
        return []
    deadline = time.monotonic() + .65
    stage = {} if trace is None else trace
    stage["dimensions"] = dict(terms=query.terms, years=sorted(query.years), quarter=query.quarter,
                               annual=query.annual, latest=query.latest, calculation=query.calculation)
    with library.database() as db:
        db.execute("BEGIN")
        docs = db.execute(
            """SELECT id AS document_id,title AS document_title,year AS edition_year,
                      source AS publisher FROM docs WHERE published=1 AND (? IS NULL OR id=?)""",
            (report_id, report_id),
        )
        titles = sorted(((_title_score(query, row), row["document_id"]) for row in map(dict, docs)),
                        key=lambda match: match[0], reverse=True)
        candidates = [ident for score, ident in titles if score >= 1][:_MAX_REPORTS]
        if report_id:
            candidates = [report_id]
        stage["catalog"] = candidates
        base = """SELECT p.id,p.doc,p.page,p.part,p.body,d.title,d.year,d.flags,d.filename,d.source
                  FROM passages p JOIN docs d ON p.doc=d.id"""
        raw = {}
        if candidates:
            markers = ",".join("?" for _ in candidates)
            # Keep a budget per document, so a long report cannot crowd out the catalog.
            for doc in candidates:
                for row in db.execute(base + " WHERE d.published=1 AND p.doc=? ORDER BY p.part LIMIT ?",
                                      (doc, _MAX_LOCAL_CHUNKS // _MAX_REPORTS)):
                    raw[row["id"]] = row
        stage["document_scan"] = list(dict.fromkeys((row["doc"],row["page"]) for row in raw.values()))
        if not report_id:
            terms = [term for term in query.indicators if term in _ALIASES or len(term) > 4][:8]
            groups = _fts_expression(terms)
            if groups:
                years = " OR ".join(f'"{year}"*' for year in sorted(query.years)[:3])
                # Split strong indicator conjunctions from relaxed matching, without asking
                # the whole library to match conversational filler or every dimension.
                clauses = [" AND ".join(groups[:2]), " OR ".join(groups)]
                db.set_progress_handler(lambda: int(time.monotonic() > deadline), 2000)
                try:
                    for clause in dict.fromkeys(clauses):
                        match = f"({clause}) AND ({years})" if years else clause
                        for row in db.execute(base + """ JOIN terms ON terms.rowid=p.id
                                              WHERE terms MATCH ? AND d.published=1 ORDER BY rank LIMIT ?""",
                                              (match, _FTS_LIMIT)):
                            raw.setdefault(row["id"], row)
                except sqlite3.OperationalError as error:
                    if "interrupted" not in str(error):
                        raise
                    stage["fts_deadline"] = True
                finally:
                    db.set_progress_handler(None, 0)
        stage["page_candidates"] = list(dict.fromkeys((row["doc"],row["page"]) for row in raw.values()))
        ranked = _rank(query, (library.as_full(library.entry(row, 0.54)) for row in raw.values()), min(limit, 12))
        pages = defaultdict(list)
        for row in raw.values():
            pages[(row["doc"], row["page"])].append(row)
        for row in ranked:
            if not row["source_page"]:
                continue
            parts = sorted(pages[(row["document_id"],row["source_page"])], key=lambda part: part["part"])
            anchor = next(i for i, item in enumerate(parts) if item["part"] == row["chunk_index"])
            adjacent = [item for item in parts[max(0, anchor - 1):anchor + 2]
                        if abs(item["part"] - row["chunk_index"]) <= 1]
            # Never replace the best chunk with a clipped preamble.
            if len(adjacent) < 2:
                continue
            text = _stitch(adjacent)
            if len(text) <= _MAX_PAGE_CHARS:
                expanded = dict(row, text=text)
                _, aligned = _score(query, expanded)
                # Keep surrounding table labels/captions when they are useful.
                # Prose with adequate dimensions keeps the original chunk budget.
                if aligned and not row["evidence_candidate"] or "|" in row["text"] or not query.quantitative:
                    row["text"] = text
                    row["evidence_candidate"] = aligned
        stage["ranked"] = [(row["document_id"], row["source_page"], row["chunk_index"],
                            row["evidence_candidate"]) for row in ranked]
    return ranked


def pack(candidates, fallback, limit, *, reserved=4):
    """Reserve several distinct relevant pages while preserving the final token budget."""
    chosen = [row for row in candidates if row.get("source_page") and row.get("evidence_candidate")][:reserved]
    if not chosen:
        return fallback[:limit]
    combined = {}
    for row in [*chosen, *fallback]:
        key = (row["document_id"], row.get("source_page") or ("chunk", row["chunk_index"]))
        combined.setdefault(key, row)
    return list(combined.values())[:limit]


def contexts(question, rows, *, budget, count_tokens, truncate):
    """Keep the first evidence pages in budget by shortening individual context entries.

    Prefer an intact table chunk. For prose, search around the most relevant
    complete sentences and retain their original text.
    """
    query = plan(question)
    slots = min(5, len(rows))
    if not slots:
        return []
    output = []
    # Context markers, title, issuer and page metadata also consume tokens.
    cap = max(100, (budget - 90 * slots) // slots)
    for row in rows:
        if len(output) >= slots:
            break
        body = row["text"]
        if count_tokens(body) <= cap:
            output.append(row)
            continue
        if "|" in body:
            # Preserve the start, including the table columns or preceding heading.
            focused = truncate(body, cap)
        else:
            sentences = re.split(r"(?<=[.!؟؛])\s+|\n+", body)
            windows = [" ".join(sentences[index:index+2]) for index in range(len(sentences))]
            best = max(windows, key=lambda window: _score(query, dict(row,text=window))[0])
            focused = truncate(best, cap)
        if focused:
            output.append(dict(row,text=focused))
    return output
