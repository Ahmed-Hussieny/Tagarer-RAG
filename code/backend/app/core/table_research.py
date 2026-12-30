"""Read explicit rows and compute year-on-year changes within one series."""

from __future__ import annotations
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import re

from app.core import library_store as library, stat_index, research_flow
from app.core.report_library import norm, DIAC
from app.core.comparison import _YEAR, _SAUDI, _OTHER

_POP = re.compile(
    r"سكان (?:ال|لل)مملك|سكان السعودي|عدد السكان|تعداد السكان|نمو السكان|النمو السكاني|population"
)
_GROWTH = re.compile(r"نمو|زياده|زيادة|زاد|growth|change|ارتفع")
_PART = re.compile(
    r"الربع|النصف|الشهر|ربع سنوي|quarter|half|month|مدينة|منطقة|محافظة|الرياض|جدة|مكة|الشرقية|الشباب|الذكور|الاناث|السعوديين|المقيمين|غير السعود|اجانب|نساء|الرجال|الفئة|العمر|السن\b|الاسر|الكثافة|density|nationals|expats|women|youth|household"
)


def population_query(q):
    q = norm(q)
    return bool(
        _POP.search(q)
        and _SAUDI.search(q)
        and not _OTHER.search(q)
        and not _PART.search(q)
        and not re.search(
            "بطالة|تضخم|الناتج|سياح|نسبة السكان|من السكان|الاطفال|اطفال|تحت|فوق|توزيع|employment|inflation", q
        )
        and len(set(_YEAR.findall(q))) == 1
    )


def source(row, quote):
    return dict(
        document_id=row["doc"],
        document_name=row["filename"],
        document_title=row["title"],
        chunk_index=row["part"],
        page=row["page"],
        publisher=row["source"],
        edition_year=row["year"],
        snippet=quote,
        language="ar",
    )


def result(lines, sources, language):
    for i, r in enumerate(sources, 1):
        label = f"[{i}] {r['document_title']}"
        if r.get("page") is not None:
            label += f" — {'ص.' if language == 'ar' else 'p.'} {r['page']}"
        lines.append(label)
    return dict(
        answer="\n\n".join(lines),
        sources=sources,
        all_contexts=sources,
        language=language,
        confidence=None,
        needs_human=not bool(sources),
        model=None,
        usage={},
    )


def numeric(s):
    return Decimal(
        s.replace("−", "-")
        .replace("٫", ".")
        .replace("٬", "")
        .replace(",", "")
        .replace("(", "-")
        .rstrip(")")
        .rstrip("%٪")
    )


def change(a, b):
    return ((b / a - 1) * 100).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)


def series_rows(db, y, report_id):
    terms = f"({y}*) AND (السكاني OR سكان OR السكان OR population)"
    rows = db.execute(
        """SELECT p.id,p.doc,p.body,p.page,p.part,d.title,d.filename,d.year,d.source
        FROM terms JOIN passages p ON p.id=terms.rowid JOIN docs d ON d.id=p.doc
        WHERE terms MATCH ? AND d.published=1 AND instr(d.flags,'unpaged')=0
        AND (? IS NULL OR d.id=?) LIMIT 500""",
        (terms, report_id, report_id),
    )
    indexed = stat_index.attach(db)
    for r in rows:
        research_flow.event("population_candidate", search=terms, document=r["doc"], chunk=r["part"], page=r["page"])
        s = norm(r["body"])
        if not _SAUDI.search(s) or _OTHER.search(s):
            continue
        if indexed:
            cells = db.execute(
                """SELECT layout,label,year,value,marker,block FROM stats.cells
                WHERE pid=? AND layout='series'""",
                (r["id"],),
            )
        else:
            cells = stat_index.tables(s)
        blocks = defaultdict(dict)
        for kind, label, year, value, marker, block in cells:
            if kind != "series" or not re.fullmatch(r"\d{1,3}(?:[.٫]\d+)?", value):
                continue
            prefix = s[max(0, block - 110) : block]
            if not re.search(
                r"(?:التعداد السكاني|النمو السكاني|عدد (?:ال)?سكان|population).{0,48}(?:بالمليون|بالملايين|million)",
                prefix,
            ):
                continue
            caption = re.split(r"التعداد السكاني|النمو السكاني|population", prefix)[-1]
            if _PART.search(caption) or re.search("مدين|ذكور|اناث|نسبة السكان", caption):
                continue
            blocks[block][year] = (numeric(value), marker)
        for offset, points in blocks.items():
            if y not in points:
                continue
            current, marker = points[y]
            prev = points.get(str(int(y) - 1))
            projected = bool(marker in ("p", "e") or (_YEAR.fullmatch(r["year"] or "") and y > r["year"]))
            if not projected or not (1 <= current < 100):
                continue
            point = next(
                (
                    m
                    for m in stat_index.PAIR.finditer(s, offset)
                    if m[1][:4] == y and numeric(m[2]) == current
                ),
                None,
            )
            if point is None:
                continue
            positions = [i for i, ch in enumerate(r["body"]) if not DIAC.match(ch)]
            label_start = list(
                re.finditer(r"التعداد السكاني|النمو السكاني|population|عدد (?:ال)?سكان", prefix)
            )[-1].start()
            quote = r["body"][positions[max(0, offset - 110) + label_start] : positions[point.end() - 1] + 1]
            if prev and (str(int(y) - 1) not in norm(quote) or not 1 <= prev[0] < 100):
                prev = None
            yield r, current, prev[0] if prev else None, quote


def projections(query, language, report_id):
    q = norm(query)
    y = _YEAR.search(q)[0]
    ar = language == "ar"
    with library.database() as db:
        matches = list(series_rows(db, y, report_id))
    if not matches:
        return None
    lines = [
        f"القيم المتاحة هنا لعدد سكان المملكة في {y} هي توقعات، ولا تثبت العدد الفعلي للسكان."
        if ar
        else f"These Saudi population projections for {y} do not establish the observed population."
    ]
    sources = []
    seen = set()
    for r, current, prev, quote in sorted(
        matches, key=lambda x: (bool(x[2]), x[0]["year"] or ""), reverse=True
    ):
        if r["doc"] in seen:
            continue
        seen.add(r["doc"])
        sources.append(source(r, quote))
        line = (
            f"{r['source'] or r['title']} [{len(sources)}] — {current} مليون نسمة في {y}"
            if ar
            else f"{r['source'] or r['title']} [{len(sources)}] — {current} million in {y}"
        )
        if _GROWTH.search(q):
            if prev:
                rate = change(prev, current)
                line += (
                    f"، مقابل {prev} مليون في {int(y) - 1}. معدل النمو السنوي المحسوب من هاتين القيمتين نحو {rate}%."
                    if ar
                    else f", versus {prev} million in {int(y) - 1}. Implied annual growth is approximately {rate}%."
                )
            else:
                line += (
                    "، ولم أجد قيمة السنة السابقة في السلسلة نفسها لحساب النمو."
                    if ar
                    else ". No verified prior-year figure in this series."
                )
        lines.append(line)
        if len(sources) == 2:
            break
    if _GROWTH.search(q) and any(m[2] for m in matches):
        lines.append(
            "حسبت النمو بقسمة الفرق على عدد سكان السنة السابقة في كل سلسلة. النسبة تقريبية لأن الأعداد منشورة بالملايين بعد التقريب، وهي تختلف عن معدل النمو السنوي المركب لعدة سنوات."
            if ar
            else "I divided the change by the previous year's population within each series. Figures are rounded, and the result is not a multi-year compound rate."
        )
    if len(sources) > 1:
        lines.append(
            "تختلف التوقعات بين الإصدارين. لا يثبت ذلك أن أحدهما مراجعة للآخر."
            if ar
            else "The projections differ. This does not establish that one revises the other."
        )
    return result(lines, sources, language)


def table_request(query):
    q = norm(query)
    return bool(
        _YEAR.search(q)
        and (
            re.search(
                r"حسب |بحسب |وفقا ل|في تقرير |لدي |عند |according to |reported by |جدول |ذكور|اناث|الاجمالي|«",
                q,
            )
            or population_query(q)
        )
    )


def table_unit(header, label, value):
    s = norm(header[-110:])
    if "مليون برميل يوميا" in s:
        return "مليون برميل يوميًا"
    s = re.sub(r"(?:التغيير|التغير)\s*\(%\)", "", s)
    if value.endswith(("%", "٪")) or re.search(r"نسب(?:ة)? مئوية|\(%\)", s):
        return "%"
    if "مؤشرات القطاعات" in s:
        return "نقطة"
    if re.search("بالالاف الاطنان|الاف الاطنان|الف طن", s):
        return "ألف طن"
    for currency, ar in (("ريال", "ريال"), ("دولار", "دولار")):
        if currency in s:
            if "مليار" in s:
                return "مليار " + ar
            if "مليون" in s:
                return "مليون " + ar
            if re.search("الاف |الف ", s):
                return "ألف " + ar
            return ar
    return ""


def grouped_answer(db, q, year, report_id, issuer):
    requested = [g for g in ("ذكور", "اناث", "الاجمالي") if g in q]
    if not requested or _OTHER.search(q):
        return None
    if not issuer and not report_id and not _SAUDI.search(q):
        return None
    rows = db.execute(
        """SELECT c.label,c.marker,c.value,c.block,p.body,p.doc,p.page,p.part,d.source,d.title,d.year,d.filename
          FROM stats.cells c JOIN passages p ON p.id=c.pid JOIN docs d ON d.id=p.doc
          WHERE c.layout='grouped' AND d.published=1 AND instr(d.flags,'unpaged')=0
          AND c.year=? AND (? IS NULL OR p.doc=?)""",
        (year, report_id, report_id),
    )
    found = defaultdict(dict)
    for r in rows:
        if r["marker"] not in requested:
            continue
        if issuer and issuer[1] not in norm(r["source"] or ""):
            continue
        if not report_id and not issuer and norm(r["source"] or "") != "الهيئة العامة للاحصاء":
            continue
        name = r["label"].split(" لكل ")[0]
        if len(name) < 6 or name not in q:
            continue
        denom = re.search(r"لكل ([\d ,٬]+)", r["label"])
        if not denom:
            continue
        explicit = re.search(r"لكل ([\d ,٬]+)", q)
        if explicit and re.sub(r"\D", "", explicit[1]) != re.sub(r"\D", "", denom[1]):
            continue
        if (r["label"], year, r["value"], r["marker"], r["block"]) not in [
            item[1:] for item in stat_index.grouped(norm(r["body"]))
        ]:
            continue
        found[r["doc"], r["page"], r["label"]][r["marker"]] = r
    eligible = [v for v in found.values() if len(v) == len(requested)]
    if len(eligible) != 1:
        return None
    cells = eligible[0]
    r = cells[requested[0]]
    label = r["label"].replace("الاصابة", "الإصابة")
    names = {"ذكور": "الذكور", "اناث": "الإناث", "الاجمالي": "الإجمالي"}
    lines = [f"{label} · {year} [1]"] + [f"{names[k]} — {cells[k]['value']}" for k in requested]
    return result(lines, [source(r, r["body"])], "ar")


def columns(query, language, report_id):
    q = norm(query)
    years = sorted(set(_YEAR.findall(q)))
    if (
        not years
        or len(years) > 6
        or re.search(r"الربع|النصف|شهر|quarter|half|month", q)
        or re.search(r"توقع|لماذا|\bسبب\b|اشرح|تعارض|تختلف|نمو|forecast|why|growth", q)
    ):
        return None
    quoted = re.search(r'["«]([^»"]{2,95})[»"]', query)
    issuer = re.search(
        r"(?:بحسب |حسب |وفقا ل|في تقرير |لدي |عند |according to |reported by )(.+?)(?=\s+(?:في |عام |لعام |خلال |بين |سنة |لسنة |\d{4})|[؟?،]|$)",
        q,
    )
    grouped = language == "ar" and len(years) == 1 and bool(re.search("ذكور|اناث|الاجمالي", q))
    if not report_id and not issuer and not grouped:
        return None
    ar = language == "ar"
    matches = defaultdict(dict)
    with library.database() as db:
        db.execute("BEGIN")
        if not stat_index.attach(db):
            return None
        if grouped:
            answer = grouped_answer(db, q, years[0], report_id, issuer)
            if answer or not (issuer or report_id):
                return answer
        sql = """SELECT c.year AS target,c.label,c.value,c.block,c.marker,p.body,p.doc,p.page,p.part,d.source,d.title,d.year,d.filename
            FROM stats.cells c JOIN passages p ON p.id=c.pid JOIN docs d ON d.id=p.doc
            WHERE c.layout='columns' AND d.published=1 AND instr(d.flags,'unpaged')=0 AND c.year=?"""
        args = [years[-1]]
        if quoted:
            sql += " AND c.label=?"
            args.append(norm(quoted[1]))
        if report_id:
            sql += " AND d.id=?"
            args.append(report_id)
        for r in db.execute(sql, args):
            research_flow.event("table_candidate", years=years, label=r["label"], document=r["doc"],
                                chunk=r["part"], page=r["page"])
            label = r["label"]
            if not quoted:
                subject = q[: issuer.start()] if issuer else q
                if len(label) < 3 or not re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", subject):
                    continue
            if issuer and (len(issuer[1]) < 3 or issuer[1] not in norm(r["source"] or "")):
                continue
            if r["marker"] in ("p", "e") or (_YEAR.fullmatch(r["year"] or "") and r["year"] < years[-1]):
                continue
            s = norm(r["body"])
            start = r["block"]
            header = s[max(0, start - 115) : start]
            if re.search(r"مستهدف|توقع|تقدير|ربع|نصف|خطة", header):
                continue
            pos = s.find(label, start)
            if pos < 0:
                continue
            # Re-read the entire header and exact row; never stitch across reports or pages.
            points = {
                y: v
                for kind, name, y, v, marker, b in stat_index.tables(s)
                if kind == "columns" and b == start and name == label and marker not in ("p", "e")
            }
            if not all(y in points for y in years):
                continue
            unit = table_unit(header, label, r["value"])
            key = (r["source"], label, unit, tuple(points[y] for y in years))
            matches[key][r["doc"]] = r
    if not matches:
        if issuer and quoted:
            research_flow.event("abstained", reason="no_table_row_matching_issuer_and_period")
            return result(
                [
                    "لم أتمكن من توثيق الصف والسنوات المطلوبة من جدول الجهة المحددة."
                    if ar
                    else "I could not verify this row and period for the requested publisher."
                ],
                [],
                language,
            )
        return None
    # Preserve disagreements across publications instead of picking the later edition as truth.
    keys = list(matches)
    if (
        len(keys) == 2
        and len(years) == 1
        and keys[0][:3] == keys[1][:3]
        and keys[0][2]
        and not set(matches[keys[0]]).intersection(matches[keys[1]])
    ):
        publisher, label, unit, _ = keys[0]
        lines = [f"{quoted[1] if quoted else label} — {publisher} · {years[0]}"]
        sources = []
        for k in sorted(
            keys, key=lambda key: max(r["year"] or "" for r in matches[key].values()), reverse=True
        ):
            r = max(matches[k].values(), key=lambda x: x["year"] or "")
            sources.append(source(r, r["body"]))
            lines.append(f"[{len(sources)}] {numeric(k[3][0]):,f} {unit}")
        lines.append(
            "وردت قيمتان للبند نفسه في إصدارين مختلفين. لا يوضح الجدولان ما إذا اختلف التصنيف أو عُدّلت الأرقام. يلزم الرجوع إلى إيضاحات القوائم قبل اعتماد إحداهما."
            if ar
            else "Two editions show different amounts. The tables alone do not establish a revision or reclassification. Check the accompanying notes."
        )
        return result(lines, sources, language)
    if len(matches) > 1:
        return result(
            [
                "وجدت أكثر من صف محتمل. حدّد التقرير أو اسم البند كما ورد في الجدول."
                if ar
                else "Multiple candidate rows. Please choose a report and its exact row label."
            ],
            [],
            language,
        )
    (publisher, label, unit, values), docs = next(iter(matches.items()))
    row = max(docs.values(), key=lambda r: r["year"] or "")
    quote = row["body"]
    display_label = quoted[1] if quoted else label
    lines = [f"{display_label} — {publisher} [1]"]
    for year, value in zip(years, values):
        lines.append(f"{year} — {numeric(value):,f} {unit}".strip())
    if row["year"] == years[-1] and re.search("ربع|نصف|quarter|half", norm(row["title"])):
        lines.append(
            "صدر التقرير خلال السنة محل السؤال. قد تتضمن القيمة السنوية تقديرًا، فلا تُعامل كحصيلة نهائية."
            if ar
            else "This interim publication may include an estimate for the year. Do not treat it as a final outturn."
        )
    if not unit:
        lines.append(
            "الوحدة غير واضحة في المقتطف. القيم معروضة كما في الجدول دون تحويل."
            if ar
            else "The excerpt does not establish the unit. Values are shown on the original scale."
        )
    if len(years) > 1 and unit:
        diff = numeric(values[-1]) - numeric(values[0])
        suffix = ("نقطة مئوية" if ar else "percentage points") if unit == "%" else unit
        lines.append(
            (f"التغير بين {years[0]} و{years[-1]} يساوي " if ar else "Change from first to last period: ")
            + f"{diff:+,f} {suffix} [1]"
        )
    return result(lines, [source(row, quote)], language)
