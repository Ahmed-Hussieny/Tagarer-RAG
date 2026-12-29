from unittest.mock import AsyncMock

import pytest

from app.core import indicators as engine, library_store as lib, rag, retrieval


def add(title, body, page=7, public=True):
    data = f"<<<PAGE {page}>>>\n{body}\n<<<END PAGE {page}>>>"
    assert lib.ingest([(title + ".txt", data.encode())])[0]["status"] == "added"
    if public:
        lib.visibility("all", True, lib.version(), True)
    return lib.catalog(title, public=False)["items"][0]["id"]


def search(question, selected=None):
    plan = engine.plan(question)
    facts, checked = engine.scan(plan, selected)
    return engine.render(plan, engine.choose(facts, plan), checked, "ar")


def test_open_metric_and_explicit_revision():
    add("أول", "بلغت نسبة التدوير في المملكة عام 2022 حسب البيانات الأولية 12%.")
    add("ثان", "تمت مراجعة نسبة التدوير في السعودية لعام 2022 من 12% إلى 14%.", 11)
    r = search("هل تتفق التقارير حول نسبة التدوير في السعودية عام 2022؟")
    assert "مراجعة صريحة" in r["answer"] and "2 نقطة مئوية" in r["answer"]
    assert {x["page"] for x in r["sources"]} == {7, 11}


def test_open_count_temporal():
    add(
        "سجل",
        "بلغ عدد المدارس في المملكة عام 2022 نحو 1,200 مدرسة. بلغ عدد المدارس في المملكة عام 2023 نحو 1,400 مدرسة.",
    )
    r = search("قارن عدد المدارس في السعودية بين 2022 و2023")
    assert "200" in r["answer"] and "ارتفع المؤشر بمقدار 200" in r["answer"]


@pytest.mark.parametrize(
    "wrong",
    [
        "بلغ معدل البطالة في السعودية في الربع الأول 2023 نحو 7%.",
        "بلغ معدل البطالة بين السعوديين في عام 2023 نحو 8%.",
        "بلغ معدل البطالة في منطقة الرياض في المملكة في عام 2023 نحو 7%.",
        "بلغ معدل البطالة في المملكة المتحدة عام 2023 نحو 8%.",
        "معدل البطالة في المملكة عام 2023 ↓1.2% 8.6%.",
        "من المتوقع أن يبلغ معدل البطالة في السعودية عام 2023 نحو 8%.",
        "بلغ معدل البطالة في المملكة عام 2022 نحو 8%.",
        "بلغ معدل البطالة في المملكة عام 2023 نحو 8 ملايين.",
    ],
)
def test_incompatible_pair(wrong):
    add("منشور", "بلغ معدل البطالة في المملكة في عام 2023 نحو 4%.")
    add("غير متكافئ", wrong)
    assert not search("هل تختلف التقارير حول معدل البطالة في المملكة عام 2023؟")["sources"]


def test_restrict_report_and_hide_draft():
    selected = add("الأول", "بلغ عدد المدارس في السعودية عام 2022 نحو 120 مدرسة.")
    add("الثاني", "في عام 2022 بلغ عدد المدارس في السعودية نحو 130 مدرسة.")
    add("مسودة", "بلغ عدد المدارس في السعودية عام 2022 نحو 410 مدرسة.", public=False)
    q = "هل تختلف التقارير حول عدد المدارس في السعودية عام 2022؟"
    assert not search(q, selected)["sources"]
    assert len(search(q)["sources"]) == 2
    assert "410" not in str(search(q))


def test_units_and_periods():
    add(
        "ملف",
        "بلغت قيمة الصادرات في المملكة عام 2022 نحو 25 مليار ريال. بلغت قيمة الصادرات في المملكة عام 2023 نحو 20 مليار دولار.",
    )
    r = search("قارن قيمة الصادرات في المملكة بين 2022 و2023")
    assert "لم أوثّق" in r["answer"] and len(r["sources"]) == 1


@pytest.mark.asyncio
async def test_scoped_native_and_page_integrity(monkeypatch):
    lookup = AsyncMock(
        return_value=[
            dict(
                document_id="native",
                document_name="example",
                document_title="Example",
                chunk_index=4,
                text="<<<PAGE 9>>>\nبلغ عدد المدارس في المملكة عام 2022 نحو 45 مدرسة.\n<<<END PAGE 9>>>",
            ),
            dict(
                document_id="other",
                document_name="x",
                document_title="X",
                chunk_index=7,
                text="بلغ عدد المدارس في المملكة عام 2022 نحو 15 مدرسة.",
            ),
        ]
    )
    monkeypatch.setattr(retrieval, "_fts_leg", lookup)
    r = await rag.rag_query("كم عدد المدارس في المملكة عام 2022؟", user_id="viewer")
    assert lookup.await_args.args[-1] == "viewer"
    assert [s["page"] for s in r["sources"]] == [9]


def test_distinguish_year_on_year_and_sequential():
    add(
        "الأول",
        "انخفض معدل البطالة بين السعوديين في الربع الثالث من عام 2023 إلى 8.6%، من 9.9% في الربع المماثل من العام السابق.",
    )
    add(
        "الثاني",
        "ارتفع معدل البطالة بين السعوديين في الربع الثالث من عام 2023 إلى 8.6% مقارنة بالربع السابق.",
    )
    r = search("هل تتفق التقارير حول معدل البطالة بين السعوديين في الربع الثالث 2023؟")
    assert "يختلف أساس المقارنة" in r["answer"]


def test_no_misrouting():
    for query in [
        "hi",
        "كم عدد التقارير في 2023؟",
        "ما سبب التضخم في السعودية في عام 2023؟",
        "ما توقعات البطالة عام 2024؟",
    ]:
        assert not engine.plan(query)


def test_subservice_not_national_total():
    add("نقل", "عدد المسافرين عبر التنفيذي خلال العام 2022م 598 ألف مسافر في المملكة.")
    assert not search("كم عدد المسافرين في المملكة عام 2022؟")["sources"]


def test_chart_caption_and_change_amount():
    add(
        "التطوع",
        "ارتفع عدد المتطوعين في المملكة بأكثر من 800 ألف متطوع ليبلغ 834 ألف متطوع لعام 2023م مقارنة بعام 2016م.",
    )
    r = search("كم عدد المتطوعين في السعودية في عام 2023؟")
    assert "834,000" in r["answer"] and "800,000" not in r["answer"]
    add(
        "المشاريع",
        "ازدهار المشاريع في السعودية لعام 2023م 813 ألف عدد المشاريع في المملكة 10 مليارات ريال في النصف الأول من عام 2023م.",
    )
    assert "813,000" in search("كم عدد المشاريع في المملكة عام 2023؟")["answer"]


def test_citizen_and_total_in_same_sentence():
    add(
        "إحصاء",
        "بلغ معدل البطالة في المملكة 4.9% في الربع الثاني من عام 2023م، كما انخفض معدل البطالة بين السعوديين خلال الربع الثاني من العام 2023م ليصل إلى 8.3% مقابل 8.5% في الربع الأول من عام 2023م.",
    )
    r = search("ما معدل البطالة بين السعوديين في الربع الثاني من عام 2023؟")
    assert "8.3%" in r["answer"] and "4.9%" not in r["answer"]


def test_no_foreign_aggregate_or_ocr_magnitude():
    add("تقرير", "أظهر تعداد السعودية لعام 2022 أن عدد السكان بلغ 32,175,224 مليون نسمة.")
    assert not search("كم عدد سكان المملكة عام 2022؟")["sources"]
    add(
        "تضخم",
        "ارتفع معدل التضخم في مجموعة اقتصادات الدول المتقدمة ليبلغ 7.3 في المئة في عام 2022 بحسب نشرة المملكة.",
    )
    assert not search("كم بلغ التضخم في السعودية عام 2022؟")["sources"]
