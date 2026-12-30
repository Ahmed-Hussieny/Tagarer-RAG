"""Read explicitly aligned observations from the published, page-numbered corpus."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
import re

from app.core import fiscal_revenue, library_store as library, research_flow, table_research
from app.core.report_library import norm

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_NUM = r"\d{1,3}(?:[.٫,]\d+)?"
_PCT = rf"(?P<value>{_NUM})\s*(?:[%٪]|في المئة|بالمئة)"
_QUARTERS = ["الاول", "الثاني", "الثالث", "الرابع"]
_AR_QUARTERS = ["الأول", "الثاني", "الثالث", "الرابع"]
_JOB = re.compile(
    rf"معدل البطالة (?:بين (?:المواطنين )?السعوديين|للسعوديين)\s+(?:في|خلال)\s+الربع (?P<q>{'|'.join(_QUARTERS)}) (?:من )?(?:عام|العام|سنة) (?P<year>20\d{{2}})م?\s*(?:،\s*)?(?:(?:تراجع|انخفض|ارتفع|بلغ|سجل)\s+)?(?:(?:ليصل )?الي |نحو |بلغ )?{_PCT}"
)
_YOY = re.compile(
    rf"مقارنة (?:بـ?\s*)?(?P<value>{_NUM})\s*(?:[%٪]|في المئة|بالمئة)\s+في الربع المماثل من (?:عام|العام) (?P<year>20\d{{2}})"
)
_GDP_HEADER = re.compile(r"نمو اجمالي الناتج المحلي الحقيقي في المملكة\d*\s*\([%٪]\)\s*")
_GDP_POINT = re.compile(r"(20\d{2})\s+(-?\d{1,2}(?:[.٫]\d+)?-?)(?![\d.٫])\s*")
_HOME = re.compile(r"نسبة تملك (?:الاسر السعودية|المواطنين) (?:للمساكن|لمساكنها)")
_HOME_DATA = re.compile(
    rf"(?:الي|بلغت|ليصل(?: معدل التملك)? الي نحو)\s*{_PCT}\s+بنهاية (?:عام|العام) (?P<year>20\d{{2}})"
)
_HOME_TARGET = re.compile(
    rf"(?:رفع )?نسبة تملك المساكن للاسر السعودية الي {_PCT} بحلول (?:عام )?(?P<year>20\d{{2}})"
)
_HOME_STEP = re.compile(rf"المستهدف المرحلي البالغ {_PCT} (?:للعام|لعام) (?P<year>20\d{{2}})")
_CENSUS = re.compile(r"اجمالي عدد السكان\s+(\d{1,3}(?:[,٬]\d{3}){2})\s+عدد السكان السعوديين")
_NATIONAL_POP = re.compile(
    r"عدد (?:الفعلي )?لسكان|العدد الفعلي لسكان|عدد سكان|عدد السكان|population|تعداد السكان"
)
_FORECAST = re.compile(r"توقع|مستهدف|كم سي|project|forecast|target")
_ACTUAL = re.compile(r"الفعلي|فعليا|actual|observed")


@dataclass(frozen=True)
class Evidence:
    row: dict
    quote: str

    def citation(self):
        return table_research.source(self.row, self.quote)


def _decimal(text):
    text = text.replace(",", ".").replace("٫", ".")
    return -Decimal(text[:-1]) if text.endswith("-") else Decimal(text)


def _rows(fts, report_id):
    with library.database() as db:
        return [
            dict(row)
            for row in db.execute(
                """
            SELECT p.doc,p.page,p.part,p.body,d.title,d.year,d.filename,d.source
            FROM terms JOIN passages p ON p.id=terms.rowid JOIN docs d ON p.doc=d.id
            WHERE terms MATCH ? AND d.published=1 AND instr(d.flags,'unpaged')=0
            AND p.page>0 AND (? IS NULL OR d.id=?)
            ORDER BY d.year DESC, bm25(terms) LIMIT 260
        """,
                (fts, report_id, report_id),
            )
        ]


def _observed_year(row, year):
    edition = row["year"] or ""
    return bool(_YEAR.fullmatch(edition) and int(edition) >= year)


def _jobs(query, scope, ar):
    if _FORECAST.search(query):
        return None
    years = {int(year) for year in _YEAR.findall(query)}
    quarter = next((q for q in _QUARTERS if f"الربع {q}" in query), None)
    if len(years) > 1 or not re.search(r"(?:ال|لل)سعوديين|saudi nationals", query):
        return None
    if re.search(r"ذكور|اناث|السعوديات|الشباب|نساء|youth|women|men\b", query):
        return None
    if not (quarter or re.search(r"احدث|حاليا|latest|current", query)):
        return None
    if re.search(r"تعارض|تتفق|تختلف|تضارب|conflict|disagree", query):
        return None
    search = '"معدل البطالة" AND (السعوديين OR للسعوديين)'
    if years:
        search += f" AND {min(years)}*"
    observations = []
    for row in _rows(search, scope):
        for m in _JOB.finditer(norm(row["body"])):
            year, q = int(m["year"]), m["q"]
            if (years and year not in years) or (quarter and q != quarter) or not _observed_year(row, year):
                continue
            tail = norm(row["body"])[m.end() : m.end() + 100]
            base = _YOY.match(tail.lstrip(" ،"))
            previous = _decimal(base["value"]) if base and int(base["year"]) == year - 1 else None
            rank = (
                year,
                _QUARTERS.index(q),
                previous is not None,
                "الهيئة العامة للاحصاء" in norm(row["source"] or ""),
            )
            observations.append((rank, _decimal(m["value"]), previous, Evidence(row, row["body"])))
    research_flow.event(
        "domain_lookup", metric="saudi_unemployment", search=search, aligned=len(observations)
    )
    if not observations:
        return None
    rank, value, previous, source = max(observations, key=lambda entry: entry[0])
    year, index = rank[:2]
    lines = (
        [f"بلغ معدل البطالة بين السعوديين {value}% في الربع {_AR_QUARTERS[index]} من عام {year} [1]."]
        if ar
        else [f"Unemployment among Saudi nationals was {value}% in Q{index + 1} {year} [1]."]
    )
    if re.search(r"احدث|حاليا|latest|current", query):
        lines.append(
            "هذه أحدث فترة أمكن توثيقها بهذا التعريف في المكتبة المفهرسة."
            if ar
            else "This is the latest period verified under this definition in the indexed library."
        )
    if previous is not None:
        gap = value - previous
        lines.append(
            f"كان المعدل {previous}% في الربع نفسه من عام {year - 1}. التغير {gap:+} نقطة مئوية [1]."
            if ar
            else f"It was {previous}% in the same quarter of {year - 1}, a change of {gap:+} percentage points [1]."
        )
    elif re.search(r"مقارنة|تغير|change|compar", query):
        lines.append(
            "لم أوثّق قيمة للربع المناظر من السنة السابقة."
            if ar
            else "No value was verified for the corresponding quarter a year earlier."
        )
    return lines, [source]


def _gdp_series(body):
    text = norm(body)
    for match in _GDP_HEADER.finditer(text):
        points = {}
        offset = match.end()
        for _ in range(12):
            point = _GDP_POINT.match(text, offset)
            if not point:
                break
            year = int(point[1])
            if points and year != min(points) - 1:
                break
            points[year] = _decimal(point[2])
            offset = point.end()
        if len(points) >= 2:
            yield points


def _gdp(query, scope, ar, today):
    years = sorted({int(year) for year in _YEAR.findall(query)})
    gdp = re.search(
        r"نمو الناتج المحلي|نمو اقتصادي|النمو الاقتصادي|نمو الاقتصاد|انكمش الاقتصاد|gdp growth|real gdp",
        query,
    )
    single = bool(
        gdp
        and len(years) == 1
        and re.search(r"السعود|المملكة|للمملكة|saudi", query)
        and not re.search(r"تعارض|تختلف|تتفق|تقارير|مراجعة|مصدر|conflict|compare", query)
    )
    avg = bool(gdp and re.search(r"متوسط|average|mean", query))
    study = (
        research_flow.is_study(query)
        and re.search(r"(?:اداء الاقتصاد السعودي|اداء اقتصاد المملكة|saudi economic performance)", query)
        and re.search(r"خمس سنوات|السنوات الخمس|five years", query)
    )
    history = bool(gdp and len(years) == 2 and re.search(r"من |بين |to |between ", query))
    if not (avg or study or history or single) or re.search(
        r"نفطي|نفطية|اسعار جارية|اسمي|توقع|مستهدف|quarter|ربع|oil|nominal|forecast", query
    ):
        return None
    if avg and len(years) != 2:
        return None
    if years and years[-1] - years[0] > 12:
        return None
    search = '"نمو اجمالي الناتج المحلي الحقيقي" AND المملكة'
    if years:
        search += f" AND ({years[0]}* OR {years[-1]}*)"
    candidates = []
    for row in _rows(search, scope):
        for series in _gdp_series(row["body"]):
            valid = {y: v for y, v in series.items() if y <= today.year and _observed_year(row, y)}
            if not valid:
                continue
            wanted = (
                list(range(years[0], years[-1] + 1)) if years else list(range(max(valid) - 4, max(valid) + 1))
            )
            subset = {y: valid[y] for y in wanted if y in valid}
            if subset:
                candidates.append(
                    ((max(subset), len(subset), row["year"]), subset, wanted, Evidence(row, row["body"]))
                )
    research_flow.event("domain_lookup", metric="real_gdp_growth", search=search, aligned=len(candidates))
    if not candidates:
        return None
    key = (lambda item: (len(item[1]), item[0])) if years else (lambda item: item[0])
    _, points, wanted, evidence = max(candidates, key=key)
    if single:
        year = years[0]
        value = points[year]
        if ar:
            movement = "انكمش" if value < 0 else "نما" if value > 0 else "لم يتغير"
            return [
                f"{movement} الناتج المحلي الإجمالي الحقيقي للمملكة في عام {year}، "
                f"وكان معدل النمو السنوي {value:f}% [1]."
            ], [evidence]
        return [f"Saudi real GDP growth was {value:f}% for the full year {year} [1]."], [evidence]
    lines = [
        "نمو الناتج المحلي الإجمالي الحقيقي للمملكة بحسب السلسلة السنوية الموثّقة [1]."
        if ar
        else "Annual Saudi real GDP growth from the verified series [1]."
    ]
    lines.append(" · ".join(f"{year} — {rate:f}%" for year, rate in sorted(points.items())) + " [1]")
    missing = sorted(set(wanted) - points.keys())
    if missing:
        lines.append(
            ("لم أوثّق في السلسلة نفسها القيم التالية: " if ar else "The same series did not verify: ")
            + ", ".join(map(str, missing))
        )
        if avg:
            lines.append(
                "المتوسط المطلوب يحتاج إلى جميع سنوات الفترة."
                if ar
                else "The requested average requires every year in the range."
            )
    elif avg:
        mean = (sum(points.values()) / len(points)).quantize(Decimal("0.01"))
        lines.append(
            f"المتوسط الحسابي لمعدلات النمو السنوية خلال {wanted[0]}–{wanted[-1]} بلغ {mean}% [1]."
            if ar
            else f"Mean annual growth over {wanted[0]}–{wanted[-1]} was {mean}% [1]."
        )
    if study:
        bottom = min(points, key=points.get)
        top = max(points, key=points.get)
        lines.append(
            f"أعلى نمو في السلسلة كان {points[top]}% في {top}، وأدنى معدل {points[bottom]}% في {bottom} [1]."
            if ar
            else f"The highest rate was {points[top]}% in {top}, and the lowest was {points[bottom]}% in {bottom} [1]."
        )
        lines.append(
            "يغطي الملخص مسار الناتج الحقيقي. الفترة المعروضة تنتهي عند آخر سنة توفرت فيها بيانات متصلة في المصدر."
            if ar
            else "The brief covers real output and ends in the last year of the contiguous verified series."
        )
    return lines, [evidence]


def _population(query, scope, ar, today):
    if not _NATIONAL_POP.search(query) or not re.search(r"المملكة|السعودي|saudi", query):
        return None
    if re.search(
        r"المتحدة|البحرين|الاردن|المغرب|الرياض|منطقة|محافظة|مدينة|المقيمين|الاجانب|السعوديين|اطفال|الذكور|الاناث|region|foreign|female|male",
        query,
    ):
        return None
    years = {int(year) for year in _YEAR.findall(query)}
    if len(years) == 1 and _ACTUAL.search(query) and min(years) > today.year and not _FORECAST.search(query):
        year = min(years)
        research_flow.event("abstained", reason="future_observation_requested")
        return (
            [
                f"عام {year} لم يبدأ بعد، لذلك لا توجد نتيجة فعلية لعدد سكان المملكة فيه. يمكن البحث عن التوقعات المنشورة لهذا العام."
                if ar
                else f"{year} has not started, so an observed Saudi population is unavailable. Published projections can be searched separately."
            ],
            [],
        )
    if _FORECAST.search(query) or re.search(r"نمو|growth|تغير|مقارن|change|compar|لماذا", query):
        return None
    if len(years) > 1 or (not years and not re.search(r"احدث|تعداد|رسمي|latest|census|official", query)):
        return None
    search = '"اجمالي عدد السكان" AND ("جدول اهم النتائج" OR "الهـرم السكاني" OR "الهرم السكاني")'
    candidates = []
    for row in _rows(search, scope):
        if not re.search(r"الهيئة العامة للاحصاء", norm(row["source"] or "")):
            continue
        t = norm(row["body"])
        m = _CENSUS.search(t)
        if not m:
            continue
        stamp = re.search(r"جدول اهم النتائج لعام (20\d{2})", t[max(0, m.start() - 55) : m.start()])
        if not stamp:
            continue
        year = int(stamp[1])
        if (years and year not in years) or not _observed_year(row, year):
            continue
        candidates.append((year, row["year"], m[1].replace("٬", ","), Evidence(row, row["body"])))
    research_flow.event("domain_lookup", metric="population", search=search, aligned=len(candidates))
    if not candidates:
        return None
    year, _, value, evidence = max(candidates, key=lambda x: x[:2])
    lines = [
        f"بلغ إجمالي سكان المملكة {value} نسمة في تعداد {year}، وفق جدول الهيئة العامة للإحصاء [1]."
        if ar
        else f"The General Authority for Statistics table records {value} residents in the {year} census [1]."
    ]
    if re.search(r"احدث|latest", query):
        lines.append(
            "هذه أحدث نتيجة تعداد أمكن توثيقها هنا. تاريخ التقرير يختلف عن سنة التعداد، وقد توجد تقديرات سكانية أحدث للفترات بين التعدادات."
            if ar
            else "This is the latest census result verified here. The report date differs from the census year and newer intercensal estimates may exist."
        )
    return lines, [evidence]


def _housing(query, scope, ar):
    if not re.search(r"تملك.*(?:مسكن|مساكن)|home ownership", query) or re.search(
        r"غير السعود|المقيمين|الرياض|محافظة", query
    ):
        return None
    if re.search(r"متوقع|توقع|forecast|projected", query):
        return None
    wants_target = bool(re.search(r"مستهدف|الهدف|هدف |2030|target", query))
    years = {int(y) for y in _YEAR.findall(query)}
    actual_years = years - {2030} if wants_target else years
    if len(actual_years) > 1:
        return None
    search = '((تملك AND المساكن AND السعودية) AND ("المستهدف المرحلي" OR "بحلول عام")) OR "نسبة التملك السكني لدي الاسر السعودية"'
    candidates = []
    for row in _rows(search, scope):
        t = norm(row["body"])
        actual = (_HOME_DATA.search(t) if _HOME.search(t) else None) or re.search(
            r"بلغت نسبة التملك السكني لدي الاسر السعودية\s+" + _PCT + r"\s+مع نهاية عام (?P<year>20\d{2})",
            t,
        )
        target, step = _HOME_TARGET.search(t), _HOME_STEP.search(t)
        if not actual:
            continue
        year = int(actual["year"])
        if (actual_years and year not in actual_years) or not _observed_year(row, year):
            continue
        candidates.append((year, bool(target), row["year"], actual, target, step, Evidence(row, row["body"])))
    research_flow.event("domain_lookup", metric="home_ownership", search=search, aligned=len(candidates))
    if not candidates:
        return None
    year, _, _, actual, target, step, evidence = max(candidates, key=lambda x: x[:3])
    value = _decimal(actual["value"])
    lines = [
        f"بلغت نسبة تملّك الأسر السعودية للمساكن {value}% بنهاية عام {year} [1]."
        if ar
        else f"Homeownership among Saudi households was {value}% at the end of {year} [1]."
    ]
    if wants_target and target:
        goal = _decimal(target["value"])
        target_year = int(target["year"])
        gap = goal - value
        lines.append(
            f"المستهدف لعام {target_year} هو {goal}%. "
            + (
                f"المعدل الموثّق في {year} أقل منه بمقدار {gap} نقطة مئوية [1]."
                if gap > 0
                else f"تحقق هذا المستوى في {year} وفق الرقم الموثق [1]."
            )
            if ar
            else f"The {target_year} target is {goal}%. The verified rate is {gap:+} percentage points below the target on a target-minus-actual basis [1]."
        )
        if step:
            step_value = _decimal(step["value"])
            lines.append(
                f"ويذكر التقرير مستهدفًا مرحليًا لعام {step['year']} عند {step_value}%، مقابل {value}% في {year} [1]."
                if ar
                else f"The report also gives an interim target of {step_value}% for {step['year']}, versus {value}% in {year} [1]."
            )
    elif wants_target:
        lines.append(
            "لم أتحقق من مستهدف مطابق للفترة المطلوبة."
            if ar
            else "No target was verified for the requested period."
        )
    return lines, [evidence]


def answer(question, language, report_id=None, *, today=None):
    q = norm(question)
    today = today or date.today()
    years = _YEAR.findall(q)
    if (
        len(set(years)) == 1
        and int(years[0]) > today.year
        and _ACTUAL.search(q)
        and re.search(r"الناتج المحلي|gross domestic product|gdp", q)
        and not _FORECAST.search(q)
    ):
        research_flow.event("abstained", reason="future_gdp_observation_requested")
        line = (
            f"عام {years[0]} لم يبدأ بعد، لذلك لا يوجد رقم فعلي للناتج المحلي الإجمالي لهذه السنة."
            if language == "ar"
            else f"{years[0]} has not started, so GDP for that year cannot yet be observed."
        )
        return table_research.result([line], [], language)
    if not library.DEFAULT.is_file():
        return None
    ar = language == "ar"
    if re.search(r"^لماذا|^why|مستهدفات.*تحققت|اسم التقرير|ما المصدر", q):
        return None
    revenue = fiscal_revenue.answer(question, language, report_id)
    if revenue is not None:
        return revenue
    result = None
    if re.search(r"بطالة|unemployment", q) and not research_flow.is_study(q):
        result = _jobs(q, report_id, ar)
    elif re.search(r"تملك|ownership", q) and not research_flow.is_study(q):
        result = _housing(q, report_id, ar)
    elif re.search(r"سكان|population", q) and not research_flow.is_study(q):
        result = _population(q, report_id, ar, today)
    elif re.search(r"ناتج|اقتصاد|gdp|economic", q):
        result = _gdp(q, report_id, ar, today)
    if result is None:
        return None
    lines, evidence = result
    research_flow.event("route", intent="verified_economic_evidence")
    return table_research.result(lines, [item.citation() for item in evidence], language)


_HOUSING_FOLLOWUPS = {
    "previous": re.compile(r"(?:و)?كم كانت (?:في )?(?:العام|السنة) السابق(?:ة)?"),
    "change": re.compile(r"(?:و)?كم (?:كانت |بلغت )?نسبة (?:الزيادة|التغير|النمو) بينهما"),
    "gap": re.compile(r"(?:و)?كم (?:يتبقي|تبقي|بقي) لتحقيق مستهدف 2030"),
    "table": re.compile(r"(?:اعرض|ضع|رتب) النتائج السابقة في جدول(?: موثق بالمصادر)?"),
}


def _followup_kind(question):
    q = norm(question).strip(" ؟?!.،")
    return next((kind for kind, pattern in _HOUSING_FOLLOWUPS.items() if pattern.fullmatch(q)), None)


def housing_followup(question, history, report_id):
    kind = _followup_kind(question)
    if not kind:
        return None
    # Walk past elliptical follow-ups, stopping at the most recent explicit topic.
    user_turns = (
        norm(m.get("content", "")) for m in reversed((history or [])[-10:]) if m.get("role") == "user"
    )
    anchor = next((turn for turn in user_turns if not _followup_kind(turn)), "")
    years = set(_YEAR.findall(anchor))
    if not (re.search(r"تملك.*(?:مسكن|مساكن)", anchor) and len(years) == 1):
        return None
    if re.search(r"الرياض|المقيمين|غير السعود|مستهدف|توقع|محافظة|مدينة", anchor):
        return None
    year = int(years.pop())
    latest = _housing(f"نسبة تملك الأسر السعودية للمساكن عام {year} ومستهدف 2030", report_id, True)
    earlier = (
        _housing(f"نسبة تملك الأسر السعودية للمساكن عام {year - 1}", report_id, True)
        if kind != "gap"
        else None
    )
    references = []

    def reference(result):
        src = result[1][0].citation()
        if src not in references:
            references.append(src)
        return f"[{references.index(src) + 1}]"

    previous = re.search(_PCT, earlier[0][0]) if earlier else None
    current = re.search(_PCT, latest[0][0]) if latest else None
    target = _HOME_TARGET.search(norm(latest[1][0].quote)) if latest else None
    if kind == "previous" and previous:
        lines = [
            f"بلغت نسبة تملّك الأسر السعودية للمساكن {previous['value']}% بنهاية {year - 1} {reference(earlier)}."
        ]
    elif kind == "change" and previous and current:
        start, end = _decimal(previous["value"]), _decimal(current["value"])
        delta = end - start
        if not start:
            return None
        growth = (delta / start * 100).quantize(Decimal(".01"))
        lines = [
            f"تغيّرت نسبة التملّك من {start}% في {year - 1} {reference(earlier)} إلى {end}% في {year} {reference(latest)}.",
            f"الفارق {delta:+} نقطة مئوية، والتغير النسبي {growth:+}%.",
        ]
    elif kind == "gap" and current and target and target["year"] == "2030":
        goal, value = _decimal(target["value"]), _decimal(current["value"])
        lines = [
            f"بلغت النسبة {value}% في {year} مقابل مستهدف {goal}% لعام 2030 {reference(latest)}.",
            f"الفجوة إلى المستهدف {max(Decimal(0), goal - value)} نقطة مئوية.",
        ]
    elif kind == "table" and (previous or current):
        lines = ["| الفترة | نسبة تملّك المساكن | المصدر |", "|---|---:|---|"]
        if previous:
            lines.append(f"| {year - 1} | {previous['value']}% | {reference(earlier)} |")
        if current:
            latest_ref = reference(latest)
            lines.append(f"| {year} | {current['value']}% | {latest_ref} |")
            if target and target["year"] == "2030":
                lines.append(f"| مستهدف 2030 | {target['value']}% | {latest_ref} |")
        if previous and current:
            start, end = _decimal(previous["value"]), _decimal(current["value"])
            refs = f"{reference(earlier)} {reference(latest)}"
            lines.append(f"| الفارق بين السنتين | {end - start:+} نقطة مئوية | {refs} |")
            if start:
                growth = ((end - start) / start * 100).quantize(Decimal(".01"))
                lines.append(f"| التغير النسبي | {growth:+}% | {refs} |")
        if current and target and target["year"] == "2030":
            gap = max(Decimal(0), _decimal(target["value"]) - _decimal(current["value"]))
            lines.append(f"| الفجوة إلى المستهدف | {gap} نقطة مئوية | {reference(latest)} |")
        return table_research.result(["\n".join(lines)], references, "ar")
    else:
        lines = ["لم أجد القيم المطلوبة لإكمال هذه المقارنة عن تملّك الأسر السعودية للمساكن."]
    return table_research.result(lines, references, "ar")
