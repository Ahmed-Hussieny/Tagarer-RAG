"""Routing, evidence selection and request-local diagnostics for analytical questions."""

import asyncio
from contextvars import ContextVar
from datetime import date
from functools import wraps
import json
import logging
import os
import re
import sqlite3
import time

from app.core import build_info, library_store as library
from app.core.report_library import norm

_log = logging.getLogger(__name__)
_trace = ContextVar("research_trace", default=None)
_started = ContextVar("research_started", default=0.0)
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
    return bool(_STUDY.search(norm(question).strip()))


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
        trace.append({"stage": stage, "t": round((time.monotonic() - _started.get()) * 1000), **data})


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
        clock = _started.set(start)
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
                        {"build": build_info.code(), "ms": round((time.monotonic() - start) * 1000), "events": events},
                        ensure_ascii=False,
                        default=str,
                    ),
                )
            _trace.reset(token)
            _started.reset(clock)

    return call


def research_queries(question):
    text = norm(question)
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
    # Explicitly enumerated dimensions are valid in any research sector.
    scope = re.split(r"\s+(?:تشمل|بما فيها|من حيث|including|covering)\s+", text, maxsplit=1)
    if len(scope) == 2:
        subject = _STUDY.sub("", scope[0]).strip(" ،,:؛")
        dimensions = list(dict.fromkeys(
            part.strip(" ؟?؛")
            for part in re.split(r"[,،؛;]+|\s+and\s+", scope[1])
            if part.strip(" ؟?؛")
        ))
        if subject and len(dimensions) > 1:
            return [f"{subject} {dimension}" for dimension in dimensions[:4]]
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


async def retrieve(question, rows, report_id, limit, use_local, *, user_id=None):
    queries = research_queries(question)
    async def search_dimension(query):
        candidates = []
        if use_local:
            try:
                candidates = await asyncio.to_thread(library.passages, query, report_id, 8)
            except (OSError, sqlite3.DatabaseError):
                event("retrieval_degraded", lane="subquestion_txt", reason="index_unavailable")
        event("retrieved", search=query, lane="subquestion_txt", passages=[identify(row) for row in candidates])
        if candidates or report_id or not user_id:
            return candidates
        from app.core import page_index
        from app.core.retrieval import _hybrid_fts

        try:
            candidates = await _hybrid_fts(
                query, 8, None, user_id, **({"own_only": True} if await asyncio.to_thread(page_index.ready) else {}))
        except Exception:
            event("retrieval_degraded", lane="subquestion_native", reason="index_unavailable")
            return []
        event("retrieved", search=query, lane="subquestion_native", passages=[identify(row) for row in candidates])
        return candidates

    ranked = await asyncio.gather(*(search_dimension(query) for query in queries))
    horizon = forward_risk(question)
    housing = bool(re.search(r"سوق الاسكان|السوق العقاري|housing market", norm(question)))
    lanes = [_rank(q, group, horizon=horizon, housing=housing) for q, group in zip(queries, ranked)]
    lanes.append(_rank(question, rows, horizon=horizon, housing=housing))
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
