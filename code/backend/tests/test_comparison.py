from decimal import Decimal

import pytest

from app.core import library_store as library, rag
from app.core.comparison import comparison_request, extract

QUESTION = "هل يوجد تعارض بين التقارير في النمو الاقتصادي في المملكة؟"
INITIAL = "تشير البيانات الأولية لعام 2023 إلى تراجع الناتج المحلي الإجمالي الحقيقي للمملكة بنسبة ٠٫٩٪."
ACTUAL = "أظهرت البيانات الفعلية لعام 2023 انخفاض الناتج المحلي الإجمالي الحقيقي للسعودية بنسبة 0.8% مقارنة بتقديرات الميزانية عند 3.1%."


def publish(title, text, page, public=True):
    data = f"<<<PAGE {page}>>>\n{text}\n<<<END PAGE {page}>>>"
    assert library.ingest([(title + ".txt", data.encode())])[0]["status"] == "added"
    if public:
        library.visibility("all", True, library.version(), True)


@pytest.mark.asyncio
async def test_exact_question_uses_only_published_matched_pages():
    publish("التقرير الأول", INITIAL, 12)
    publish("التقرير الثاني", ACTUAL, 5)
    publish("المسودة", "تمت مراجعة نمو الناتج المحلي الإجمالي الحقيقي للمملكة لعام 2023 من -0.9% إلى 9%.", 7, False)
    result = await rag.rag_query(QUESTION, user_id="local-test")
    assert result["sources"] == result["all_contexts"]
    assert [s["page"] for s in result["sources"]] == [12, 5]
    assert "٠٫٩٪" in result["sources"][0]["snippet"]
    assert "3.1" not in str(result)
    for expected in ("-0.9%", "-0.8%", "0.1 نقطة مئوية", "أولية", "فعلية", "لا يربط"):
        assert expected in result["answer"]
    assert not (await rag.rag_query(QUESTION + " 2022", user_id="local-test"))["sources"]


@pytest.mark.asyncio
async def test_revision_requires_explicit_link():
    publish("تقرير", INITIAL, 4)
    publish("نشرة", "تمت مراجعة نمو الناتج المحلي الإجمالي الحقيقي للمملكة لعام 2023 من -0.9% إلى -0.8%.", 8)
    result = await rag.rag_query("Do reports conflict on Saudi GDP growth in 2023?", user_id="test")
    assert "explicitly revises" in result["answer"]
    assert "0.1 percentage points" in result["answer"]
    assert "-0.9% إلى -0.8%" in result["sources"][1]["snippet"]


@pytest.mark.asyncio
async def test_no_mix_across_years_or_duplicate_documents():
    publish("تقرير", INITIAL + " " + ACTUAL, 4)
    publish("نشرة", ACTUAL.replace("2023", "2022"), 8)
    result = await rag.rag_query(QUESTION, user_id="test")
    assert not result["sources"] and "لا أستطيع" in result["answer"]


@pytest.mark.parametrize("text", [
    INITIAL.replace("لعام", "للربع الرابع لعام"), INITIAL.replace("الحقيقي", "الاسمي"),
    INITIAL.replace("للمملكة", "للمملكة المتحدة"), INITIAL.replace("للمملكة", "للأنشطة النفطية في المملكة"),
    INITIAL.replace("تشير", "تتوقع"), INITIAL.replace("٠٫٩٪", "٢٠ مليون ريال"),
    INITIAL.replace("لعام 2023", ""), INITIAL.replace("بنسبة", "عن المقدر في الميزانية بنسبة"),
])
def test_reject_incompatible(text):
    assert not list(extract(dict(page=1, flags="", body=text, year="2024", source="")))


def test_accept_decimal_comma():
    obs, = extract(dict(page=1, flags="", body=INITIAL.replace("٠٫٩٪", "1,7%"), year="2024", source=""))
    assert obs.rate == Decimal("-1.7")


@pytest.mark.parametrize("suffix", [" في الربع الأول", " الاسمي", " غير النفطي", " في 2022 و2023"])
def test_do_not_redirect_other_questions(suffix):
    assert not comparison_request(QUESTION + suffix)


@pytest.mark.asyncio
async def test_matching_values_have_no_invented_disagreement():
    publish("أول", INITIAL, 4)
    publish("ثان", ACTUAL.replace("0.8%", "0.9%"), 8)
    result = await rag.rag_query(QUESTION, user_id="test")
    assert "يتفق التقريران" in result["answer"]
    assert "الفارق" not in result["answer"]
    assert len(result["sources"]) == 2
