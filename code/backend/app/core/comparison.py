"""Compare reported observations, never infer revision lineage from catalog dates."""
import re
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations

from app.core import library_store as library, research_flow
from app.core.report_library import DIAC, norm

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_SAUDI = re.compile(r"(?:ال|لل)سعودي|(?:ال|لل)مملكة(?! المتحدة| المغربية| الاردنية)|\b(?:saudi|ksa)\b")
_OTHER = re.compile(r"العالمي|الامارات|الاردن|مصر|الكويت|البحرين|عمان|قطر|المتحدة|المغرب|دول المجلس|دول الخليج|global|uae")
_PARTIAL = re.compile(r"ربع|نصف|اشهر|شهري|فصلي|ربعي|quarter|half|monthly|\b[qh][1-4]\b")
_FORECAST = re.compile(r"توقع|متوقع|يرجح|مرجح|مستهدف|مرتقب|التنبؤ|ميزانية العام المقبل")
_GDP = re.compile(r"(?:الناتج المحلي الاجمالي|اجمالي الناتج المحلي) الحقيقي")
_RATE = re.compile(r"(?<![\d.٫,])(?:[%٪]\s*[+−-]?\d{1,2}(?:[.٫,]\d+)?|[+−-]?\d{1,2}(?:[.٫,]\d+)?\s*(?:[%٪]|في المئة|بالمئة))")
_DOWN = re.compile(r"انخفض|انخفاض|تراجع|انكماش|انكمش|تقلص")
_UP = re.compile(r"ارتفاع|ارتفع|زاد|زيادة|\bنما\b|نموا")
_STAGE = {
    "initial": ("بيانات أولية", "preliminary"),
    "actual": ("بيانات فعلية", "actual"),
    "revised": ("تقدير مُراجع", "revised"),
    "final": ("بيانات نهائية", "final"),
    "unknown": ("مرحلة التقدير غير مذكورة", "estimate status unspecified"),
}


def comparison_request(query):
    q = norm(query)
    return bool(re.search(r"تعارض|متعارض|تتعارض|متناقض|مختلف|تتفق|فرق بين|تناقض|تضارب|تباين|اختلف|اختلاف|تختلف|conflict|disagree|contradict|discrepanc|"
                          r"(?:قارن|مقارنة|compare).*(?:تقارير|تقريرين|reports)", q)
                and re.search(r"نمو (?:ال)?اقتصاد|نمو الناتج المحلي|الناتج المحلي الاجمالي الحقيقي.*نمو|economic growth|gdp growth|growth of .*gdp", q)
                and _SAUDI.search(q) and not _OTHER.search(q)
                and not re.search(r"نفط|قطاع|اسمي|للفرد|توقع|تضخم|بطالة|oil|sector|nominal|per capita|forecast", q)
                and not _PARTIAL.search(q) and len(set(_YEAR.findall(q))) <= 1)


@dataclass(frozen=True)
class Observation:
    year: str
    rate: Decimal
    stage: str
    excerpt: str
    row: dict
    previous: Decimal | None = None


def _number(raw):
    return Decimal(re.search(r"[+\-]?\d+(?:\.\d+)?", raw.replace("٫", ".").replace(",", ".").replace("−", "-"))[0])


def extract(row):
    if not row.get("page") or "unpaged" in (row["flags"] or ""):
        return
    # Do not borrow a year, a rate or an estimate label from a different sentence.
    for sentence in re.split(r"(?<!\d)\.|\.(?!\d)|[؛!?؟\n]", row["body"]):
        s = norm(sentence)
        metric = _GDP.search(s)
        if not metric:
            continue
        start = metric.start()
        prefix = s[:start]
        if len(prefix) > 180 or _RATE.search(prefix):
            continue
        rate = _RATE.search(s, metric.end())
        if not rate or rate.start() - metric.end() > 75 or re.search(r"\d{4}م?\s+\d{4}", prefix):
            continue
        tail = s[rate.end():]
        after = re.match(r"\s*(?:(?:في|خلال)\s+)?(?:عام|سنة)\s+\d{4}م?", tail)
        end = rate.end() + (after.end() if after else 0)
        scope = s[:end]
        years = set(_YEAR.findall(scope))
        if len(years) != 1 or not re.search(r"(?:عام|سنة)\s+\d{4}", scope):
            continue
        year = years.pop()
        if _YEAR.fullmatch(row["year"] or "") and year > row["year"]:
            continue
        if (_PARTIAL.search(scope) or _OTHER.search(scope) or _FORECAST.search(s)
                or re.search(r"نفط|للانشطة|القطاع|للفرد|بالاسعار الجارية|نصيب|العام المالي|الميزانية|التضخم|البطالة|للنشاط|الدخل|نقاط مئوية|نقطة مئوية", scope)):
            continue
        if not _SAUDI.search(scope) and not (
            row["source"] in {"وزارة المالية", "الهيئة العامة للإحصاء", "البنك المركزي السعودي", "وزارة الاقتصاد والتخطيط"}
            and _SAUDI.search(norm(row["body"])) and not _OTHER.search(norm(row["body"]))
        ):
            continue
        previous = None
        value = _number(rate[0])
        if re.search(r"مراجعة|المنقحة|المعدلة|تم تعديل|تم تنقيح", scope):
            if _DOWN.search(scope) or _UP.search(scope):
                continue  # “contraction revised from X to Y” needs a separate sign convention
            stage = "revised"
            update = re.match(r"\s*الي\s*(" + _RATE.pattern + ")", tail)
            if update and re.search(r"من\s*$", s[:rate.start()]):
                previous, value = value, _number(update[1])
                end = rate.end() + update.end()
            elif not re.search(r"الي\s*$|المعدلة|المنقحة", s[:rate.start()]):
                continue
        else:
            if re.search(r"الاولي[ةه]|اوليا|تقديرات سريعة|التقديرات السريعة", scope):
                stage = "initial"
            elif "الفعلي" in scope:
                stage = "actual"
            elif "النهائي" in scope:
                stage = "final"
            else:
                stage = "unknown"
            down, up = _DOWN.search(scope), _UP.search(scope)
            if (down and (up or "+" in rate[0])) or (up and value < 0):
                continue
            if down:
                value = -abs(value)
            elif not up and "نمو" not in scope:
                continue
        if abs(value) > 100 or re.match(
            r"\s*(?:للانشطة|للقطاع|علي اساس ربعي|في الربع|في النصف|خلال الربع|خلال النصف|[-−])", s[end:]
        ):
            continue
        # Map normalized offsets back to the original OCR, including diacritics.
        annual = re.match(r"\s*علي اساس سنوي", s[end:])
        if annual:
            end += annual.end()
        positions = [i for i, char in enumerate(sentence) if not DIAC.match(char)]
        snippet = sentence[:positions[end - 1] + 1].strip()
        yield Observation(year, value, stage, snippet, row, previous)


def _rank(pair):
    a, b = pair
    stages = {a.stage, b.stage}
    return (a.previous == b.rate or b.previous == a.rate,
            "initial" in stages and bool(stages & {"actual", "revised", "final"}),
            a.year, a.row["source"] != b.row["source"], "unknown" not in stages)


def _pair(observations):
    # All inputs here have the same unit, geography, real GDP definition and annual basis.
    unique = {}
    ambiguous = set()
    for obs in observations:
        key = (obs.year, obs.row["doc"])
        if key in unique and unique[key].rate != obs.rate:
            ambiguous.add(key)
        if key not in unique or unique[key].stage == "unknown":
            unique[key] = obs
    values = [o for key, o in unique.items() if key not in ambiguous]
    pairs = ((a, b) for a, b in combinations(values, 2)
             if a.year == b.year and a.row["title"] != b.row["title"] and norm(a.excerpt) != norm(b.excerpt))
    return max(pairs, key=_rank, default=None)


def compare(query, language, *, recovered=None):
    year = _YEAR.search(norm(query))
    terms = ("المحلي الاجمالي الحقيقي AND (المملكة OR السعودية OR للسعودية OR بالسعودية OR للمملكة OR بالمملكة OR السعودي)"
             + (f" AND {year[0]}*" if year else ""))
    if recovered is None:
        with library.database() as db:
            rows = db.execute("""
                SELECT p.doc,p.page,p.part,p.body,d.title,d.year,d.flags,d.filename,d.source
                FROM terms JOIN passages p ON p.id=terms.rowid JOIN docs d ON d.id=p.doc
                WHERE terms MATCH ? AND d.published=1 ORDER BY terms.rowid DESC LIMIT 2000
            """, (terms,)).fetchall()
    else:
        rows = [
            dict(doc=row["document_id"], page=row["source_page"], part=row["chunk_index"],
                 body=row["text"], title=row.get("document_title", ""), year=row.get("edition_year") or "",
                 flags="", filename=row.get("document_name", ""), source=row.get("publisher") or "")
            for row in recovered if row.get("source_page")
        ]
    checked, observations = set(), []
    for row in rows:
        checked.add(row["doc"])
        candidates = [o for o in extract(dict(row)) if not year or o.year == year[0]]
        research_flow.event("comparison_candidate", search=terms, document=row["doc"], chunk=row["part"],
                            page=row["page"], reason="matched" if candidates else "period_scope_or_value_unverified")
        observations.extend(candidates)
    pair = _pair(observations)
    ar = language == "ar"
    result = dict(sources=[], all_contexts=[], language=language, usage={}, model=None, confidence=None)
    if not pair:
        research_flow.event("abstained", reason="no_comparable_pair")
        result["answer"] = (
            "لم أجد في المقاطع المنشورة التي فحصتها تقريرين يوثّقان نمو الناتج المحلي الإجمالي الحقيقي للمملكة للسنة نفسها مع رقم الصفحة. لذلك لا أستطيع إثبات التعارض أو نفيه."
            if ar else "I could not verify two page-cited estimates of annual Saudi real GDP growth for the same year. The evidence is insufficient to establish or rule out a conflict."
        )
        return result
    a, b = sorted(pair, key=lambda o: (o.stage != "initial", o.previous is not None))
    gap = abs(b.rate - a.rate)
    linked = b.previous == a.rate or a.previous == b.rate
    if ar:
        lead = ("يتفق التقريران على معدل النمو." if not gap else
                "يوثّق أحد التقريرين مراجعة صريحة للقيمة الأخرى." if linked else
                "يوجد اختلاف في الرقم المنشور، لكن الأدلة لا تثبت تعارضًا إحصائيًا.")
        lines = [lead, f"قارنت نمو الناتج المحلي الإجمالي الحقيقي للمملكة لعام {a.year} كاملًا مقارنة بالعام السابق."]
    else:
        lead = ("The two growth rates agree." if not gap else
                "One report explicitly revises the other reported value." if linked else
                "The reported rates differ, but this does not establish a statistical contradiction.")
        lines = [lead, f"I compared Saudi annual real GDP growth for {a.year} against the preceding year."]
    for i, obs in enumerate((a, b), 1):
        r = obs.row
        label = _STAGE[obs.stage][0 if ar else 1]
        page = "ص." if ar else "p."
        issuer = f'، {r["source"]}' if r["source"] and r["source"].removeprefix("ال") not in r["title"] else ""
        lines.append(f'[{i}] {obs.rate:f}% ({label}) — {r["title"]}{issuer}، {page} {r["page"]}.')
        result["sources"].append(dict(document_id=r["doc"], document_name=r["filename"],
            document_title=r["title"], chunk_index=r["part"], page=r["page"], publisher=r["source"],
            edition_year=r["year"], snippet=obs.excerpt, language="ar"))
    if gap:
        if ar:
            lines.append(f"الفارق المطلق بين المعدلين [1] و[2] هو {gap:f} نقطة مئوية.")
            if a.rate < 0 and b.rate < 0:
                lines.append("يتفق التقريران على انكماش الاقتصاد، ويختلفان في حجمه.")
            if {a.stage, b.stage} == {"initial", "actual"}:
                lines.append("وصف البيانات بأنها فعلية يميّزها عن توقعات الميزانية، ولا يعني أنها نهائية أو أنها تعديل للتقدير الأولي.")
            if not linked:
                lines.append("لا يربط المقتطفان القيمتين بمراجعة صريحة. للتحقق من السبب نحتاج إلى نشرة الحسابات القومية وسجل المراجعات للفترة نفسها.")
        else:
            lines.append(f"The absolute gap between [1] and [2] is {gap:f} percentage points.")
            if a.rate < 0 and b.rate < 0:
                lines.append("Both reports show a contraction of different magnitudes.")
            if {a.stage, b.stage} == {"initial", "actual"}:
                lines.append("Actual data are distinct from forecasts, but are not necessarily final or a revision of the preliminary estimate.")
            if not linked:
                lines.append("Neither excerpt explicitly links the values through a revision. Check the national accounts release and revision history for that year.")
    lines.append(f"نطاق البحث: فحصت مقاطع من {len(checked)} تقريرًا في المكتبة النصية المنشورة. الحكم يخص التقريرين المذكورين فقط."
                 if ar else f"Screened passages from {len(checked)} published library reports. This conclusion applies only to the cited pair.")
    result.update(answer="\n\n".join(lines), all_contexts=result["sources"], needs_human=False)
    return result
