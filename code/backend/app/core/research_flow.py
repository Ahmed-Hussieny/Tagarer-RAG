"""Routing, evidence selection and request-local diagnostics for analytical questions."""

import asyncio
from contextvars import ContextVar
from datetime import date
from functools import wraps
import json
import logging
import os
import re
import time

from app.core import library_store as library
from app.core.report_library import norm

_log = logging.getLogger(__name__)
_trace = ContextVar("research_trace", default=None)
_STUDY = re.compile(
    r"^(?:اعد|اكتب|انشئ|جهز|قدم|اعمل|اريد|ابغى|prepare|write|draft|produce)\s+(?:لي\s+)?(?:an?\s+)?(?:دراسة|تقرير(?:ا)?|ملخص(?:ا)? تنفيذيا|تحليل(?:ا)?|study|report|executive summary)"
)
_ANALYSIS = re.compile(
    r"^حلل|ما العلاقة|كيف تؤثر|ما مدى|لماذا|الفرص.{0,20}(?:و|and)المخاطر|احسب|\b(?:calculate|analy[sz]e|explain|why)\b"
)
_OFFICIAL = re.compile(r"احدث|^(?:كم|ما).*(?:الرسمي|رسميا)|\b(?:latest|official)\b")
_SCOPE = re.compile(
    r"حجم السوق|العرض والطلب|العرض|الطلب|النمو المتوقع|المخاطر|الفرص|التحديات|المنهجيات|اعداد السياح|الانفاق السياحي|الطاقة الاستيعابية للفنادق"
)
_AUTHORITY = re.compile(
    r"الهيئة العامة للاحصاء|البنك المركزي السعودي|وزارة المالية|وزارة السياحة|وزارة الاستثمار|الهيئة العامة للعقار"
)
_STOP = set(
    "التي الذي عبر ماذا أعد كم عدد كيف ماهي هي ما لماذا قارن احسب حلل حسب وفقا دراسة تقرير التحليل للمملكة المملكة السعودية السعودي تقارير مصادر مؤشر معدل احدث الرسمي".split()
)

_STOP_TERMS = set(library.keywords(" ".join(sorted(_STOP)))) | {t.removeprefix("ال") for t in _STOP} | _STOP


def is_study(question):
    q = norm(question).strip()
    return bool(_STUDY.search(q) or re.search(r"(?:^|[،,]\s*و?)اعد جدول|[،,]\s*واعد (?:تقرير|دراسة)", q))


def multi_document_summary(question):
    q = norm(question)
    return bool(
        re.search(r"لخص|تلخيص|ملخص|summari[sz]e|summary", q)
        and re.search(
            r"(?:ال|لل)تقارير المتاحة|عدة تقارير|مختلف التقارير|التقارير المنشورة|multiple reports|across reports",
            q,
        )
    )


def forward_risk(question):
    q = norm(question)
    return bool(
        re.search(r"مخاطر|risks?", q) and re.search(r"المقبلة|القادمة|المقبل|القادم|next |future|ahead", q)
    )


def analytical(question):
    return (
        is_study(question)
        or forward_risk(question)
        or bool(_ANALYSIS.search(norm(question)) or _OFFICIAL.search(norm(question)))
    )


def needs_synthesis(question):
    q = norm(question)
    return is_study(q) or bool(
        re.search(
            r"منهجيات|منهجية|الاصدارات الاولية|المراجعات الاحصائية|ما المصدر الاصلي|مستهدفات.*تحقق|(?:احسب|ما متوسط|كم متوسط).*(?:نمو|معدل)|"
            r"methodolog|original source|(?:calculate|average).*(?:growth|rate)",
            q,
        )
    )


def arithmetic_request(question):
    return bool(
        re.search(r"^(?:احسب|ما متوسط|كم متوسط|calculate|what is the average)", norm(question).strip())
    )


def official_requested(question):
    return bool(
        re.search(
            r"البيانات الرسمية|احصائية رسمية|بيانات رسمية|official data|official statistics", norm(question)
        )
    )


def event(stage, **data):
    trace = _trace.get()
    if trace is not None:
        trace.append({"stage": stage, **data})


def identify(row):
    return {
        "document": str(row.get("document_id", "")),
        "chunk": row.get("chunk_index"),
        "page": row.get("source_page", row.get("page")),
    }


def audited(func):
    @wraps(func)
    async def call(query, *args, **kwargs):
        enabled = os.getenv("RESEARCH_TRACE", "").lower() in {"1", "true"}
        events = [] if enabled else None
        token = _trace.set(events)
        start = time.monotonic()
        try:
            result = await func(query, *args, **kwargs)
            event(
                "outcome",
                sources=[identify(row) for row in result.get("sources", [])],
                status=result.get("response_kind") or ("cited" if result.get("sources") else "no_citations"),
            )
            return result
        except Exception as exc:
            event("error", kind=type(exc).__name__)
            raise
        finally:
            if enabled:
                _log.info(
                    "research_trace %s",
                    json.dumps(
                        {"ms": round((time.monotonic() - start) * 1000), "events": events},
                        ensure_ascii=False,
                        default=str,
                    ),
                )
            _trace.reset(token)

    return call


def research_queries(question):
    text = norm(question)
    if multi_document_summary(text) and "برنامج الاسكان" in text:
        return [
            "برنامج الاسكان انجازات تملك الاسر السعودية",
            "برنامج الاسكان المستفيدين التمويل السكني",
            "برنامج الاسكان الوحدات السكنية العرض",
        ]
    if is_study(text) and re.search(r"قطاع السياحة|السياحة في المملكة", text):
        return [
            "السياحة السعودية الاداء اعداد السياح الانفاق السياحي",
            "السياحة السعودية المستهدفات الاستراتيجية",
            "السياحة السعودية فرص الاستثمار الضيافة",
            "السياحة السعودية المخاطر تحديات",
        ]
    if forward_risk(question):
        return ["مخاطر افاق الاقتصاد السعودي", "المخاطر الاقتصادية السعودية المالية النمو"]
    if re.search(r"الاصدارات الاولية|المراجعات الاحصائية", text):
        return [
            "مراجعة تقديرات الناتج المحلي الاجمالي بيانات اولية معدلة",
            "الهيئة العامة للاحصاء مراجعة السلاسل الزمنية التقديرات السابقة",
        ]
    if re.search(r"سوق الاسكان|housing market", text) and is_study(text):
        return [
            "سوق الاسكان السعودية الصفقات السكنية حجم السوق",
            "الاسكان السعودية العرض الوحدات السكنية",
            "الاسكان السعودية الطلب التمويل السكني",
            "الاسكان السعودية توقعات النمو",
            "الاسكان السعودية المخاطر تحديات المعروض",
        ]
    # Extract each dimension and retain its subject. Bound fan-out for latency.
    axes = list(
        dict.fromkeys(
            axis
            for match in _SCOPE.findall(text)
            for axis in (("العرض", "الطلب") if match == "العرض والطلب" else (match,))
        )
    )
    subject = re.split(
        r"\s+(?:تشمل|بما فيها|من حيث|مع توثيق|بالربط بين|including|covering)\s+", text, maxsplit=1
    )[0]
    subject = _STUDY.sub("", subject).strip()
    if not subject or not axes:
        return []
    return [f"{subject} {axis}" for axis in axes[:5]]


def _terms(text):
    cleaned = re.sub(r"\b(?:و|ب|ل)ال", "ال", text)
    return {token for token in library.keywords(cleaned) if token not in _STOP_TERMS and not token.isdigit()}


def _rank(query, rows, *, horizon=False, housing=False):
    terms = _terms(query)
    years = set(re.findall(r"(?:19|20)\d{2}", norm(query)))
    latest = bool(_OFFICIAL.search(norm(query)))
    accepted = []
    for row in rows:
        body = norm(row.get("text", ""))
        title = norm(row.get("document_title", ""))
        edition = str(row.get("edition_year") or "")
        if horizon and (
            not re.fullmatch(r"(?:19|20)\d{2}", edition)
            or not date.today().year - 2 <= int(edition) <= date.today().year
        ):
            event("excluded", **identify(row), reason="outside_recent_risk_window", search=query)
            continue
        if horizon and not re.search(r"مخاطر|risk", body):
            event("excluded", **identify(row), reason="missing_risk_discussion", search=query)
            continue
        if housing and not re.search(r"اسكان|سكني|مساكن|عقار|housing|residential|real estate", body):
            event("excluded", **identify(row), reason="no_housing_indicator_in_passage", search=query)
            continue
        matched = sum(term in body or term in title for term in terms)
        if terms and not matched:
            event("excluded", **identify(row), reason="no_topic_terms", search=query)
            continue
        period = int(bool(years.intersection(re.findall(r"(?:19|20)\d{2}", body))))
        official = int(bool(_AUTHORITY.search(norm(row.get("publisher") or ""))))
        recent = int(edition) if (latest or horizon) and re.fullmatch(r"(?:19|20)\d{2}", edition) else 0
        accepted.append(((matched, period, official, recent), row))
    return [row for _, row in sorted(accepted, key=lambda item: item[0], reverse=True)]


async def retrieve(question, rows, report_id, limit, use_local, *, study=False):
    queries = research_queries(question)
    groups = (
        await asyncio.gather(*(asyncio.to_thread(library.passages, q, report_id, 8) for q in queries))
        if use_local
        else []
    )
    ranked = [list(group) for group in groups]
    for q, group in zip(queries, ranked):
        event("retrieved", search=q, lane="subquestion_txt", passages=[identify(row) for row in group])
    horizon = forward_risk(question)
    housing = bool(re.search(r"سوق الاسكان|السوق العقاري|housing market", norm(question)))
    lanes = [_rank(q, group, horizon=horizon, housing=housing) for q, group in zip(queries, ranked)]
    lanes.append(_rank(question, rows, horizon=horizon, housing=housing))
    if study and use_local:
        # Second pass on the strongest published report for each dimension.
        jobs = [
            (q, lane[0]["document_id"])
            for q, lane in zip(queries or [question], lanes)
            if lane and library.is_report(lane[0]["document_id"])
        ]
        pages = await asyncio.gather(*(asyncio.to_thread(library.passages, q, doc, 3) for q, doc in jobs))
        for (q, _), page_rows in zip(jobs, pages):
            event(
                "retrieved",
                lane="within_candidate_report",
                search=q,
                passages=[identify(row) for row in page_rows],
            )
            lanes.append(_rank(q, page_rows, horizon=horizon, housing=housing))
    selected = {}
    for offset in range(max(map(len, lanes), default=0)):
        for lane in lanes:
            if offset >= len(lane):
                continue
            row = lane[offset]
            key = (row["document_id"], row["chunk_index"])
            selected.setdefault(key, row)
    used = list(selected.values())[:limit]
    for row in list(selected.values())[limit:]:
        event("excluded", **identify(row), reason="context_candidate_limit")
    return used, queries
