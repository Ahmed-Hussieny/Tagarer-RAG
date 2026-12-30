"""Page-grounded quantitative research. Match observations before doing arithmetic."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations

from app.core import library_store as library, stat_index, table_research, research_flow
from app.core.comparison import _STAGE, _YEAR, _SAUDI, _FORECAST, _OTHER
from app.core.report_library import norm
from app.core.research import _PERIODS


# Search synonyms improve recall. Unknown indicators use the requested phrase verbatim.
@dataclass(frozen=True)
class Metric:
    name: str
    english: str
    question: str
    aliases: tuple[str, ...]
    kind: str
    authority: str = ""


METRICS = (
    Metric(
        "معدل البطالة",
        "Unemployment rate",
        "بطالة|unemployment",
        ("معدل البطالة", "نسبة البطالة", "unemployment rate"),
        "%",
        "للإحصاء|للعمل",
    ),
    Metric(
        "التضخم",
        "Inflation",
        "تضخم|inflation",
        ("معدل التضخم", "مؤشر التضخم", "inflation rate"),
        "%",
        "للإحصاء|المركزي",
    ),
    Metric(
        "عدد السكان",
        "Population",
        "عدد (?:ال)?سكان|population",
        ("عدد سكان", "عدد السكان", "population"),
        "count",
        "للإحصاء",
    ),
    Metric(
        "عدد السياح الوافدين",
        "Inbound tourists",
        "سياح.*وافد|inbound tourists",
        ("عدد السياح الوافدين", "inbound tourists"),
        "count",
        "السياحة",
    ),
    Metric(
        "تدفقات الاستثمار الأجنبي المباشر",
        "FDI inflows",
        "تدفقات الاستثمار الاجنبي المباشر|fdi inflows",
        ("تدفقات الاستثمار الأجنبي المباشر", "fdi inflows"),
        "money",
        "الاستثمار|المركزي",
    ),
    Metric(
        "نسبة تملك المساكن",
        "Home ownership rate",
        "تملك.*(?:مساكن|مسكن)|home ownership",
        (
            "نسبة تملك الأسر السعودية للمساكن",
            "نسبة تملك المساكن",
            "home ownership rate",
        ),
        "%",
        "الإسكان|للإحصاء",
    ),
    Metric(
        "عدد الحجاج",
        "Hajj pilgrims",
        "عدد الحجاج|hajj pilgrims",
        ("عدد الحجاج", "hajj pilgrims"),
        "count",
        "للإحصاء|الحج",
    ),
)
_COMPARE = re.compile(
    r"تعارض|تناقض|تضارب|اختلاف|تباين|تختلف|تتفق|تطابق|مختلف|قارن|مقارنة|conflict|compare|agree|differ|contradict"
)
_PART = re.compile(
    r"ربع|نصف|اشهر|شهري|فصلي|يناير|فبراير|مارس|ابريل|مايو|يونيو|يوليو|اغسطس|سبتمبر|اكتوبر|نوفمبر|ديسمبر|quarter|half|month|\b[qh][1-4]\b"
)
_BAD = re.compile(
    r"منتظر|مستهدف|تقديرات الميزانية|المقدر في الميزانية|forecast|expected|target|projected|scenario"
)
_GROUP = re.compile(
    r"غير السعوديين|السعوديين|السعوديات|المواطنين|الشباب|الاناث|الذكور|النساء|الرجال|الوافدين|من خارج المملكة|من داخل المملكة|saudi nationals|youth|women|men\b"
)
_REGION = re.compile(
    r"الرياض|جدة|مكة|المدينة المنورة|الشرقية|القصيم|الدمام|عسير|تبوك|جازان|نجران|الباحة|حائل|الجوف|riyadh|jeddah"
)
_VALUE = re.compile(
    r"(?<![\d.,٫٬])(?P<pre>[%٪]?)\s*(?P<n>[−+-]?(?:\d{1,3}(?:[,٬]\d{3})+|\d+)(?:[.٫,]\d+)?)"
    r"(?![\d٫٬])\s*(?P<scale>تريليون|مليار|مليون(?:ا)?|الف|billion|million|thousand)?\s*"
    r"(?P<unit>[%٪]|بالمئة|في المئة|percent|ريال(?: سعودي)?|دولار(?: امريكي)?|sar\b|usd\b|نسمة|حاج\b|معتمر|سائح|طن\b|برميل|شخص|طالب|منشاة|مسافر|وظيفة|متر مربع|كيلومتر|موظف|اسرة|people|tourists)?"
)
_SCALE = {
    "الف": 3,
    "thousand": 3,
    "مليون": 6,
    "مليونا": 6,
    "million": 6,
    "مليار": 9,
    "billion": 9,
    "تريليون": 12,
}
_PERIOD = {
    "النصف الأول": "H1",
    "النصف الثاني": "H2",
    "الربع الأول": "Q1",
    "الربع الثاني": "Q2",
    "الربع الثالث": "Q3",
    "الربع الرابع": "Q4",
}


def period(s):
    s = s.replace("للربع", "الربع").replace("للنصف", "النصف")
    labels = [label for label, pattern in _PERIODS if pattern.search(s)]
    return labels[0] if len(labels) == 1 else None if labels or _PART.search(s) else ""


def groups(s):
    return frozenset(
        "السعوديين"
        if t in ("المواطنين", "saudi nationals")
        else "الشباب"
        if t == "youth"
        else "الوافدين"
        if t == "inbound"
        else t
        for t in _GROUP.findall(s.replace("للسعوديين", "السعوديين").replace("inbound tourists", "الوافدين"))
    )


@dataclass(frozen=True)
class Plan:
    metrics: tuple[Metric, ...]
    years: tuple[str, ...]
    part: str
    cross: bool
    question: str


def plan(query):
    q = " ".join(norm(query).split()).replace("البطاله", "البطالة").replace("السعوديه", "السعودية")
    years = tuple(sorted(set(_YEAR.findall(q))))
    if table_research.population_query(q) and re.search(r"نمو|growth|توقع|projected|projection|forecast", q):
        return Plan((next(m for m in METRICS if m.english=="Population"),),years,"",False,q)
    part = period(q)
    if (
        part is None
        or len(years) > 6
        or re.search(
            r"عدد التقارير|عدد الملفات|عدد الوثائق|عدد الدراسات|كم تقرير|كم ملف|عدد المرات|ما هي|تعريف|ما معني|define|how many reports",
            q,
        )
        or _FORECAST.search(q)
        or _BAD.search(q)
        or re.search(
            r"لماذا|اشرح|اسباب|سبب|لخص|why|explain|summar|نمو السكان|population growth|نسبة نمو|معدل نمو|growth rate",
            q,
        )
    ):
        return None
    relative = re.search(r"العام السابق|السنة السابقة|الربع السابق|previous year|last year|previous quarter", q)
    across_reports = re.search(r"تقارير|تقريرين|المصادر|مصدرين|reports|sources",q)
    disagreement = re.search(r"تعارض|تناقض|تضارب|تتفق|تطابق|conflict|disagree|contradict",q)
    cross = bool(_COMPARE.search(q) and (across_reports or disagreement)) and len(years) < 2 and not relative
    if not cross and not years:
        return None
    if re.search(
        r"السكان.*نمو|gdp|الناتج المحلي|النمو الاقتصادي|العلاقة بين|ما اثر|what causes",
        q,
    ):
        return None
    metrics = tuple(m for m in METRICS if re.search(m.question, q))
    if not metrics:
        # A literal label works for new domains without changing the vocabulary.
        labels = re.findall(r"[«\"]([^»\"]{3,65})[»\"]", query)
        if not labels:
            match = re.search(
                r"(?:عدد |مؤشر |اجمالي |معدل |نسبة |قيمة |حجم |كمية |number of |total |rate of )[^،؟?]{2,75}",
                q,
            )
            if match:
                labels = [
                    re.split(
                        r"\s+(?:في |خلال |لسنة |لعام |عام |بين |سنة |\d{4}|in |for |during |between )",
                        match[0],
                    )[0].strip()
                ]
        if not labels or len(labels) > 3 or any(len(x.split()) < 2 for x in labels):
            return None
        metrics = tuple(
            Metric(
                x,
                x,
                "",
                (x,),
                "%"
                if re.match(r"نسبة|معدل|rate", x)
                else "count"
                if x.startswith(("عدد ", "number of "))
                else "any",
            )
            for x in labels
        )
    if len(metrics) > 3 or len(metrics) * max(1, len(years)) > 8:
        return None
    return Plan(metrics, years, part, cross and len(metrics) == 1, q)


@dataclass
class Fact:
    metric: Metric
    year: str
    value: Decimal
    unit: str
    stage: str
    basis: str
    quote: str
    row: dict
    rank: tuple
    old: Decimal | None = None


def quantity(m, metric):
    raw = m["n"].replace("−", "-").replace("٫", ".").replace("٬", "")
    unit = m["pre"] or m["unit"] or ""
    if unit in ("%", "٪", "percent", "بالمئة", "في المئة"):
        unit = "%"
    elif unit.startswith("ريال") or unit == "sar":
        unit = "SAR"
    elif unit.startswith("دولار") or unit == "usd":
        unit = "USD"
    elif metric.kind == "count" and unit not in ("%", "SAR", "USD"):
        unit = "count"
    if (
        not unit
        or (metric.kind == "%" and unit != "%")
        or (metric.kind == "count" and unit != "count")
        or (metric.kind == "money" and unit not in ("SAR", "USD"))
    ):
        return None
    if "," in raw:
        raw = raw.replace(",", "" if unit != "%" and len(raw.split(",")[-1]) == 3 else ".")
    if raw.count(".") > 1 or len(raw) > 24 or (unit == "%" and m["scale"]):
        return None
    if unit == "%" and re.match(r"(?:قيمة|حجم|كمية|اجمالي|إجمالي)\s", metric.name):
        return None  # "7%" is how much the value changed, not the value
    value = Decimal(raw) * 10 ** _SCALE.get(m["scale"], 0)
    if (unit == "count" and (value < 0 or value % 1 or (m["scale"] and Decimal(raw) >= 100000))) or (
        unit == "%" and abs(value) > 100
    ):
        return None
    return value, unit


def extract(row, metric, p):
    text = row["body"]
    if not row["page"] or "unpaged" in (row["flags"] or ""):
        return
    for sentence in re.split(r"(?<!\d)\.|\.(?!\d)|[؛!?؟\n]", text):
        s = norm(sentence.strip())
        # A new predicate can introduce a different measure and comparison period.
        if "، كما " in s:
            clauses = re.split(r"، كما ", s)
            targets = [
                c for c in clauses if any(norm(x) in c for x in metric.aliases) and groups(c) == groups(p.question)
            ]
            if len(targets) == 1 and _YEAR.search(targets[0]):
                s = targets[0]
        pos = next(
            (
                re.search(r"(?<!\w)(?:و|ل|ب)?" + re.escape(norm(x)) + r"(?!\w)", s)
                for x in metric.aliases
                if re.search(r"(?<!\w)(?:و|ل|ب)?" + re.escape(norm(x)) + r"(?!\w)", s)
            ),
            None,
        )
        if not pos or pos.start() > 185 or len(s) > 600:
            continue
        # Stop before a comparator, target or a second observation.
        end = re.search(
            r"\s+(?:مقارنة|مقارنه|مقابل|وهو ما يمثل|المستهدف|حيث بلغت نسبة|وهو اقل|وهو اعلي|compared|versus)\b",
            s[pos.end() :],
        )
        if end:
            s = s[: pos.end() + end.start()]
        if (
            metric.name == "عدد السكان"
            and "تعداد" in s
            and s[pos.start() :].startswith("عدد سكان المملكة")
            and re.search(r"\d,\d{3} اجمالي $", s[: pos.start()])
        ):
            s = s[: pos.end() + len(" المملكة")]
        s = re.split(r"، (?:بانخفاض|بارتفاع|بزيادة) (?:قدره|قدرها|بلغت)", s)[0]
        if len(s) < pos.end():
            continue
        if metric.kind == "count" and re.match(
            r"\s+(?:عبر|المستفيدين من|الذين|التي|لدي|التابعين|في شركة|في مطار|الخاص|الدوليين|المحليين)\b",
            s[pos.end() :],
        ):
            continue
        # A chart caption can precede its label, followed by another chart on the same line.
        reverse = re.search(
            r"(?:عام|سنة)\s+(?:19|20)\d{2}م?\s+(\d+(?:[.٫]\d+)?)\s+(الف|مليون)\s+$", s[: pos.start()]
        )
        if reverse and metric.kind == "count" and re.match(r"\s+في (?:المملكة|السعودية)\s+\d", s[pos.end() :]):
            s = s[: pos.end()] + re.match(r"\s+في (?:المملكة|السعودية)", s[pos.end() :])[0]
        else:
            reverse = None
        if _BAD.search(s) or _FORECAST.search(s) or period(s) != p.part:
            continue
        if re.search(
            r"منطقة |مدينة |محافظة |دول العالم|الدول العربية|دول مجلس|اقليم|region of",
            s,
        ) and not _REGION.search(p.question):
            continue
        if set(_REGION.findall(s)) != set(_REGION.findall(p.question)) or groups(s) != (
            groups(p.question) if len(p.metrics) == 1 else groups(norm(metric.name))
        ):
            continue
        if (
            re.search(
                r"دول |اقتصادات|للاقتصادات|الشرق الاوسط|افريقيا|\bاسيا\b|اوروبا|الدول |النامية|العالمي|المتقدمة|اسواق ناشئة|[↑↓=]|طرق الحساب|اخر تحديث",
                s,
            )
            or _OTHER.search(s[pos.start() :])
            or _OTHER.search(p.question)
        ):
            continue
        official = bool(metric.authority and re.search(metric.authority, row["source"] or ""))
        national = _SAUDI.search(s) or "الهيئة العامة للاحصاء" in s or _REGION.search(s)
        if (_SAUDI.search(p.question) or metric.question) and not national:
            continue
        if re.search(
            r"نمو |التغير في |نسبة تغير|نسبة ارتفاع|نسبة انخفاض|حصة |نسبة من |growth in",
            s[max(0, pos.start() - 22) : pos.start()],
        ):
            continue
        if metric.name == "عدد السكان" and re.search(r"الذين|سكان (?:منطقة|مدينة)|المستفيد|خدمات|لكل ", s):
            continue
        dates = list(_YEAR.finditer(s))
        if not dates or len({y[0] for y in dates}) != 1:
            continue
        year = dates[0][0]
        if p.years and year not in p.years or _YEAR.fullmatch(row["year"] or "") and row["year"] < year:
            continue
        stage = next(
            (
                key
                for key, pat in (
                    ("revised", r"مراجعة|منقحة|معدلة|revised"),
                    ("initial", r"اولية|مبدئية|preliminary"),
                    ("final", r"نهائية|final"),
                    ("actual", r"الفعلية|المحقق|actual"),
                )
                if re.search(pat, s)
            ),
            "unknown",
        )
        basis = next(
            (
                name
                for name, pat in (
                    ("census", "تعداد|census"),
                    ("constant", "الثابتة|الحقيقي|constant prices"),
                    ("current", "الجارية|الاسمي|current prices"),
                    ("average", "متوسط|average"),
                    ("end", "نهاية|end of"),
                )
                if re.search(pat, s)
            ),
            "",
        )
        if reverse:
            value = Decimal(reverse[1].replace("٫", ".")) * 10 ** _SCALE[reverse[2]]
            if value % 1 == 0:
                yield Fact(
                    metric,
                    year,
                    value.to_integral_value(),
                    "count",
                    stage,
                    basis,
                    sentence.strip(),
                    row,
                    (official, False, True, -len(s)),
                )
            continue
        # A census caption may put the total immediately before the label.
        if metric.name == "عدد السكان" and basis == "census":
            total = re.search(r"(\d{1,3}(?:[,٬]\d{3}){2,})\s+(?:اجمالي )?$", s[: pos.start()])
            if (
                total
                and dates[0].start() < total.start()
                and not re.search(r"مليون|الف ", s[total.end() : pos.end()])
            ):
                n = Decimal(total[1].replace(",", "").replace("٬", ""))
                yield Fact(
                    metric,
                    year,
                    n,
                    "count",
                    stage,
                    basis,
                    sentence.strip(),
                    row,
                    (official, True, True, -len(s)),
                )
                continue
        age = re.search(r"اعمارهم بين (\d{1,2}) الي (\d{1,2}) عاما", s)
        if age:
            basis += f" age {age[1]}–{age[2]}"
        # A change amount before "to reach" is not the resulting level.
        endpoint = re.search(
            r"ب(?:اكثر من|نحو|مقدار)?\s*[\d.,]+\s*(?:الف|مليون|مليار)?[^،]{0,23}ل(?:يبلغ|تبلغ|يصل الي|تصل الي)\s+",
            s[pos.end() :],
        )
        values = []
        for m in _VALUE.finditer(s, pos.end()):
            if m.start("n") - pos.end() > 120:
                break
            if endpoint and m.start("n") < pos.end() + endpoint.end():
                continue
            if age and age.start() <= m.start("n") < age.end():
                continue
            if any(y.start() <= m.start("n") < y.end() for y in dates):
                continue
            between = s[pos.end() + (endpoint.end() if endpoint else 0) : m.start("n")]
            if metric.kind == "count" and re.search(r"اكثر من|اقل من|بمقدار|زيادة قدرها|بنسبة|اكثر عن", between):
                break
            if re.search(
                r"نسبة (?:نمو|تغير)|عدد |معدل |ترخيص|منها |منهم |بزيادة |بانخفاض |بتراجع |لتصل نسبة|الذكور|الاناث|حيث بلغ عدد",
                between,
            ):
                break
            if (
                metric.kind == "count"
                and not m["unit"]
                and not m["scale"]
                and re.match(r"[\d/\-]|\s*(?:%|٪|هـ|عام|سنة)", s[m.end() :])
            ):
                break
            val = quantity(m, metric)
            if not val:
                break
            values.append((val, m))
            if stage != "revised":
                break
        if not values:
            continue
        old = None
        if len(values) > 1:
            (prev, one), (new, two) = values[:2]
            if (
                not re.search(r"(?:من|from)\s*$", s[: one.start()])
                or prev[1] != new[1]
                or not re.fullmatch(r"\s*(?:الي|to)\s*", s[one.end() : two.start()])
            ):
                continue
            old = prev[0]
        (value, unit), match = values[-1]
        if (
            re.search(
                r"(?:ارتفع|انخفض|تراجع|زاد).{0,80}(?:بمقدار|بنسبة)\s*$",
                s[: match.start()],
            )
            and metric.kind == "%"
        ):
            continue
        if re.search(r"\b(?:من|from)\s*$", s[: match.start()]) or re.match(
            r"\s*(?:الي|to)\s*\d", s[match.end() :]
        ):
            continue
        if len(values) > 2 or abs(dates[0].start() - match.start("n")) > 170:
            continue
        rank = (
            official,
            stage in ("final", "revised", "actual"),
            bool(row["source"]),
            -len(s),
        )
        if unit == "count":
            value = value.to_integral_value()
        if re.search(r"\d+\s*[%٪]\s*\d+|\d+\s+\d+\s*[%٪]", s) and metric.kind == "%":
            continue
        yield Fact(metric, year, value, unit, stage, basis, sentence.strip(), row, rank, old)
        # Resolve an explicit "previous year" only for the same named annual rate.
        if metric.kind == "%" and not p.part and old is None and stage == "unknown":
            follow = re.search(r"مقارنة بنسبة (\d+(?:[.٫]\d+)?)% في العام السابق", norm(sentence))
            if follow and follow.start() > match.end() - 1 and follow.start() - match.end() < 30:
                previous_year = str(int(year) - 1)
                if previous_year in p.years:
                    yield Fact(
                        metric,
                        previous_year,
                        Decimal(follow[1].replace("٫", ".")),
                        unit,
                        stage,
                        basis,
                        sentence.strip(),
                        row,
                        rank,
                    )


def scan(p, report_id):
    facts, checked = [], set()
    if not library.DEFAULT.is_file():
        return facts, checked
    with library.database() as db:
        db.execute("BEGIN")
        indexed=stat_index.attach(db)
        for metric in p.metrics:
            phrases = ['"' + norm(alias).replace('"', '""') + '"' for alias in metric.aliases]
            for year in p.years or ("",):
                expr = "(" + " OR ".join(phrases) + ")" + (" AND " + year + "*" if year else "")
                sql = """SELECT p.doc,p.page,p.part,p.body,d.title,d.year,d.flags,d.filename,d.source
                    FROM terms JOIN passages p ON p.id=terms.rowid JOIN docs d ON d.id=p.doc
                    WHERE terms MATCH ? AND d.published=1"""
                args = [expr]
                if indexed:
                    sql+=" AND EXISTS (SELECT 1 FROM stats.signals sig WHERE sig.pid=p.id AND instr(sig.years,?)>0)"
                    args.append(year)
                if report_id:
                    sql += " AND d.id=?"
                    args.append(report_id)
                for row in db.execute(sql + " ORDER BY terms.rowid DESC LIMIT 1200", args):
                    checked.add(row["doc"])
                    items = list(extract(dict(row), metric, p))
                    research_flow.event("indicator_candidate", document=row["doc"], chunk=row["part"],
                                        page=row["page"], search=expr,
                                        reason="matched" if items else "period_scope_or_value_unverified")
                    facts.extend(items)
    return facts, checked


def choose(facts, p):
    buckets = defaultdict(dict)
    ambiguous = set()
    for f in facts:
        # Unknown geographic scope in open-vocabulary requests is publisher-specific.
        geo = "SA" if f.metric.question or _SAUDI.search(norm(f.quote)) else f.row["source"] or f.row["doc"]
        key = (f.metric, f.unit, f.basis, geo)
        slot = (f.year, f.row["doc"])
        prior = buckets[key].get(slot)
        if prior and prior.value != f.value:
            ambiguous.add((key, slot))
        if not prior or prior.rank < f.rank:
            buckets[key][slot] = f
    best = {}
    for key, by_doc in buckets.items():
        metric = key[0]
        group = [v for k, v in by_doc.items() if (key, k) not in ambiguous]
        if not group:
            continue
        if p.cross:
            pairs = (
                (a, b)
                for a, b in combinations(group, 2)
                if a.year == b.year and a.row["title"] != b.row["title"] and norm(a.quote) != norm(b.quote)
            )

            def priority(pair):
                a, b = pair
                return (
                    a.year,
                    a.old == b.value or b.old == a.value,
                    a.row["source"] != b.row["source"],
                    a.rank,
                    b.rank,
                )

            pair = max(pairs, key=priority, default=None)
            if pair:
                score = priority(pair)
                if metric not in best or score > best[metric][0]:
                    best[metric] = (
                        score,
                        sorted(pair, key=lambda f: f.stage != "initial"),
                    )
        else:
            by_year = {}
            for f in sorted(group, key=lambda x: x.rank):
                by_year[f.year] = f
            chosen = [by_year[y] for y in p.years if y in by_year] if p.years else [by_year[max(by_year)]]
            score = (len(chosen), max(x.rank for x in chosen))
            if metric not in best or score > best[metric][0]:
                best[metric] = (score, chosen)
    return {m: v[1] for m, v in best.items()}


def display(value, unit, ar):
    suffix = {
        "count": "",
        "SAR": " ريال" if ar else " SAR",
        "USD": " دولار" if ar else " USD",
    }.get(unit, unit)
    if unit in ("SAR", "USD", "count"):
        for power, word, en in ((9, "مليار", "billion"), (6, "مليون", "million")):
            scaled = value / 10**power
            if abs(scaled) >= 1 and scaled == scaled.quantize(Decimal("0.01")):
                return format(scaled.normalize(), "f") + " " + (word if ar else en) + suffix
    return format(value, ",f" if unit in ("count", "SAR", "USD") else "f") + suffix


def render(p, chosen, checked, language):
    ar = language == "ar"
    sources, lines = [], []
    for metric in p.metrics:
        label = metric.name if ar else metric.english
        if metric.name == "معدل البطالة" and groups(p.question) and ar:
            label += (" بين " if ar else " among ") + ", ".join(sorted(groups(p.question)))
        selected = chosen.get(metric, [])
        if not selected:
            lines.append(
                (
                    f"لم أجد في التقارير المفهرسة رقمًا موثّقًا لهذا المؤشر: {label}."
                    if ar
                    else f"Insufficient comparable evidence for {label}."
                )
            )
            continue
        refs = []
        for f in selected:
            r = f.row
            source = dict(
                document_id=r["doc"],
                document_name=r["filename"],
                document_title=r["title"],
                publisher=r["source"],
                edition_year=r["year"],
                chunk_index=r["part"],
                page=r["page"],
                snippet=f.quote,
                language="ar" if re.search("[ء-ي]", f.quote) else "en",
            )
            if source not in sources:
                sources.append(source)
            ref = sources.index(source) + 1
            refs.append(f"[{ref}]")
            date = ((p.part if ar else _PERIOD.get(p.part, "")) + " " + f.year).strip()
            stage = " (" + _STAGE[f.stage][0 if ar else 1] + ")" if f.stage != "unknown" else ""
            value = display(f.value, f.unit, ar)
            if " age " in f.basis:
                stage += " (" + f.basis.split(" age ")[1] + (" عامًا)" if ar else " years)")
            lines.append(f"{label} · {date} — {value}{stage} [{ref}]")
        if p.cross:
            a, b = selected
            if a.basis != b.basis:
                lines.append(
                    "يذكر [1] المتوسط صراحة، ولا يحدد [2] طريقة التجميع. لا يمكن تأكيد تكافؤ القياسين أو الحكم بوجود تعارض."
                    if ar
                    else "Only [1] explicitly reports an average. The aggregation method in [2] is unclear, so comparability remains unverified."
                )
                continue
            if a.value == b.value:
                lines.append("يتفق التقريران على القيمة المنشورة." if ar else "Both reports give the same value.")
                bases = []
                for fact, ref in zip(selected, refs):
                    text = norm(fact.quote)
                    if "الربع المماثل من العام السابق" in text:
                        bases.append(
                            (
                                ref,
                                "الربع نفسه من العام السابق" if ar else "the same quarter a year earlier",
                            )
                        )
                    elif "الربع السابق" in text:
                        bases.append(
                            (
                                ref,
                                "الربع السابق مباشرة" if ar else "the preceding quarter",
                            )
                        )
                if len({v for _, v in bases}) == 2:
                    (r1, t1), (r2, t2) = bases
                    lines.append(
                        f"يختلف أساس المقارنة. يقارن {r1} مع {t1}، بينما يقارن {r2} مع {t2}. لذلك قد يختلف اتجاه التغير رغم اتفاق المعدل."
                        if ar
                        else f"The baselines differ. {r1} uses {t1}, while {r2} uses {t2}. This can explain different directions of change."
                    )
            elif a.old == b.value or b.old == a.value:
                lines.append(
                    "وردت مراجعة صريحة بين هاتين القيمتين في أحد المصدرين."
                    if ar
                    else "One source explicitly revises one value to the other."
                )
            else:
                lines.append(
                    "تختلف القيمتان. لا يثبت المقتطفان أن إحداهما مراجعة للأخرى، ولا يكفي الفرق لإثبات تعارض منهجي."
                    if ar
                    else "The figures differ. The excerpts do not establish a revision or a methodological conflict."
                )
        missing = [y for y in p.years if y not in {f.year for f in selected}]
        if missing:
            lines.append(
                ("لم أوثّق قيمة متكافئة لعام " if ar else "No comparable figure for ") + ", ".join(missing)
            )
        if len(selected) > 1 and not missing:
            a, b = selected[0], selected[-1]
            diff = b.value - a.value
            unit = (" نقطة مئوية" if ar else " percentage points") if a.unit == "%" else a.unit
            if p.cross:
                title = "الفارق المطلق" if ar else "Absolute gap"
                diff = abs(diff)
            else:
                title = "التغير من أول فترة إلى آخرها" if ar else "Change from first to last period"
            citations = " ".join(dict.fromkeys((refs[0], refs[-1])))
            if not p.cross:
                title = (
                    ("ارتفع المؤشر بمقدار" if diff > 0 else "انخفض المؤشر بمقدار")
                    if ar
                    else ("Increase of" if diff > 0 else "Decrease of")
                )
                if not diff:
                    title = "لم يتغير المؤشر" if ar else "Unchanged"
                diff = abs(diff)
            if diff:
                lines.append(f"{title} {display(diff, unit, ar)} {citations}")
            elif not p.cross:
                lines.append(f"{title} {citations}")
    if len(chosen) > 1:
        lines.append(
            "لا يثبت تزامن المؤشرات علاقة سببية."
            if ar
            else "Simultaneous observations do not establish causation."
        )
    if p.cross and not sources:
        lines.append(
            "لم أجد تقريرين مختلفين في النتائج لنفس الفترة والوحدة والنطاق، فلا يمكن إثبات التعارض أو نفيه."
            if ar
            else "No comparable pair. A conflict cannot be confirmed or ruled out."
        )
    for i, r in enumerate(sources, 1):
        page = ("ص. " if ar else "p. ") + str(r["page"])
        lines.append(f"[{i}] {r['document_title']} — {page}")
    if p.cross:
        lines.append(
            f"راجعت مقاطع من {len(checked)} تقريرًا. يقتصر الحكم على الأدلة المعروضة."
            if ar
            else f"Screened excerpts from {len(checked)} reports. Findings apply only to cited evidence."
        )
    return dict(
        answer="\n\n".join(lines),
        sources=sources,
        all_contexts=sources,
        model=None,
        language=language,
        usage={},
        confidence=None,
        needs_human=not bool(sources),
    )


async def investigate(p, language, user_id, report_id):
    facts, checked = await asyncio.to_thread(scan, p, report_id)
    chosen = choose(facts, p)
    population=table_research.population_query(p.question)
    wants_growth=population and table_research._GROWTH.search(p.question)
    if population and research_flow.official_requested(p.question):
        observed = [fact for fact in facts if re.search(r"الهيئة العامة للاحصاء|general authority for statistics",
                                                        norm(fact.row["source"] or ""))]
        chosen = choose(observed, p)
        if not chosen:
            research_flow.event("abstained", reason="official_observation_unverified")
            response = render(p, {}, checked, language)
            reference_year = p.years[0]
            response["answer"] = (
                f"لم أتحقق من رقم سكاني رسمي لعام {reference_year} في التقارير المفهرسة."
                if language == "ar" else f"I could not verify an official population figure for {reference_year} in the indexed reports."
            )
            return response
    if population and library.DEFAULT.is_file() and (not chosen or re.search("توقع|projection|forecast",p.question)):
        projection=await asyncio.to_thread(table_research.projections,p.question,language,report_id)
        if projection:return projection
    if not report_id and (len(chosen) < len(p.metrics) or any(len(v) < len(p.years) for v in chosen.values())):
        from app.core import page_index
        from app.core.retrieval import _fts_leg
        from app.core.report_library import PAGE, END

        # The shared corpus was scanned above; with a page index only private uploads remain.
        scope = {"own_only": True} if await asyncio.to_thread(page_index.ready) else {}
        for metric in p.metrics:
            rows = await _fts_leg(metric.aliases[0], 40, None, user_id, **scope)
            for row in rows:
                checked.add(row["document_id"])
                # A chunk index is not a page. Only use explicitly delimited pages.
                for start in PAGE.finditer(row["text"]):
                    end = END.search(row["text"], start.end())
                    if not end or end[1] != start[1] or PAGE.search(row["text"], start.end(), end.start()):
                        continue
                    mapped = dict(
                        doc=row["document_id"],
                        filename=row["document_name"],
                        title=row["document_title"] or row["document_name"],
                        source="",
                        year="",
                        flags="",
                        page=int(start[1]),
                        part=row["chunk_index"],
                        body=row["text"][start.end() : end.start()],
                    )
                    facts.extend(extract(mapped, metric, p))
        chosen = choose(facts, p)
    if p.cross and not chosen:
        # Preserve usable evidence when one source omits the aggregation method.
        # Never calculate a gap across different bases.
        for a, b in combinations(facts, 2):
            if (
                a.year == b.year
                and a.metric == b.metric
                and a.unit == b.unit
                and a.row["doc"] != b.row["doc"]
                and a.row["title"] != b.row["title"]
                and {a.basis, b.basis} == {"", "average"}
                and _SAUDI.search(norm(a.quote))
                and _SAUDI.search(norm(b.quote))
            ):
                chosen[a.metric] = sorted((a, b), key=lambda f: f.basis != "average")
                break
    if not checked and not p.cross and not library.DEFAULT.is_file():
        return None  # retain ordinary retrieval for open-ended or non-numeric wording
    if not chosen:
        research_flow.event("abstained", reason="no_qualified_indicator_evidence")
    response=render(p, chosen, checked, language)
    if wants_growth:
        response["answer"]+="\n\n"+("لم أتحقق من معدل النمو السنوي أو من قيمتين متتاليتين متكافئتين لحسابه." if language=="ar" else "I could not verify the annual growth rate or two comparable consecutive observations.")
    return response
