"""Sentence-level verification, elliptical turns and catalog listings."""
from unittest.mock import AsyncMock, patch

import pytest

from app.core import conversation, figure_check, rag, report_listing
from app.core.rag import Context


def _ctx(text, title="تقرير", key="d", part=0):
    return Context(text=text, document_id=key, chunk_index=part, score=1.0, document_title=title)


BUDGET = _ctx("النمو 2024م نمو الناتج المحلي الحقيقي 2.0% الناتج المحلي الاسمي (مليار ريال) 4,649 التضخم 1.7%")


@pytest.mark.parametrize("answer", [
    "في عام 2024 جاءت النتائج كما يلي:\n• بلغ التضخم 1.7% [Doc 1].",           # repeats only the asked year
    "بلغ الناتج الاسمي 4,649 مليار ريال [Doc 1]. أي نحو 4.65 تريليون ريال [Doc 1].",  # another scale
    "بلغ النمو الحقيقي 2.0% والتضخم 1.7% [Doc 1]. الفرق بينهما 0.3 نقطة مئوية [Doc 1].",
])
def test_supported_statements_are_accepted(answer):
    assert not rag._has_unsupported_numeric_claim(answer, "مؤشرات عام 2024", [BUDGET])


@pytest.mark.parametrize("answer", [
    "بلغ التضخم 1.9% [Doc 1].",
    "بلغ التضخم 1.7%.\nوارتفع بنسبة 15.0% [Doc 1].",
    "بلغ الناتج 4.649 مليار ريال [Doc 1].",                    # wrong scale
    "بلغ الناتج 4,649 مليار ريال عام 2023 [Doc 1].",           # year absent from the passage
    "بلغ عدد السكان 35 مليون نسمة.",                          # no source at all
    "بلغ النمو 2.0% والتضخم 1.7% [Doc 1]. ومجموعهما 5.7% [Doc 1].",
])
def test_unsupported_statements_are_rejected(answer):
    assert rag._has_unsupported_numeric_claim(answer, "مؤشرات عام 2024", [BUDGET])


def test_share_is_recomputed_from_cited_inputs():
    context = [_ctx("الإناث 12,496,629 السعوديات 9,358,131 تعداد 2022")]
    given = "عدد السعوديات 9,358,131 من أصل 12,496,629 أنثى [Doc 1]. "
    assert not rag._has_unsupported_numeric_claim(given + "نسبتهن 74.9%.", "احسب النسبة", context)
    assert rag._has_unsupported_numeric_claim(given + "نسبتهن 73.9%.", "احسب النسبة", context)
    # Inputs that were never cited prove nothing.
    assert rag._has_unsupported_numeric_claim("نسبتهن 74.9%.", "احسب النسبة", context)


def test_number_words_in_the_passage_support_digits():
    context = [_ctx("استقبال أكثر من 100 مليون سائح خلال 2023 قبل الموعد بسبع سنوات")]
    assert not rag._has_unsupported_numeric_claim("تحقق الهدف قبل 7 سنوات [Doc 1].", "متى؟", context)
    assert rag._has_unsupported_numeric_claim("تحقق الهدف قبل 6 سنوات [Doc 1].", "متى؟", context)


def test_title_year_dates_a_passage_only_when_it_names_no_other_year():
    title = "أداء الميزانية لعام 2024"
    answer = "بلغ الدين 1,216 مليار ريال في 2024 [Doc 1]."
    assert not rag._has_unsupported_numeric_claim(answer, "الدين 2024", [_ctx("الدين 1,216 مليار", title)])
    assert rag._has_unsupported_numeric_claim(answer, "الدين 2024", [_ctx("الدين 1,216 مليار في 2022", title)])


def test_one_wrong_sentence_no_longer_removes_the_right_ones():
    text = "بلغ التضخم 1.7% [Doc 1]. لذلك بلغ عدد السكان 35 مليون [Doc 1]."
    kept = rag._keep_supported_claims(text, "التضخم 2024", [BUDGET], "ar")
    assert "1.7%" in kept and "35" not in kept and "بقية التفاصيل" in kept
    assert rag._keep_supported_claims("بلغ عدد السكان 35 مليون [Doc 1].", "السكان", [BUDGET], "ar") is None


def test_chance_matches_are_not_accepted_as_calculations():
    assert figure_check.derived("الفرق 5", {"5"}, set(), ["10", "15", "40"]) == set()
    assert figure_check.derived("عدد المدارس 25", {"25"}, set(), ["10", "15"]) == set()


OPENING = {"role": "user", "content": "كم بلغ عدد سكان السعودية عام 2022؟"}


@pytest.mark.parametrize("turn, previous", [
    ("وكم عدد الإناث منهم؟", False), ("وكم عدد السعوديات فقط؟", False), ("احسب نسبتهم من إجمالي الإناث.", True),
    ("قارن ذلك بعام 2024.", True), ("اعرض النتائج في جدول مع المصادر.", True),
])
def test_elliptical_turn_keeps_the_topic(turn, previous):
    resolved = conversation.resolve(turn, [OPENING, {"role": "assistant", "content": "x"}])
    assert resolved.text == f"{OPENING['content']} {turn}" and resolved.uses_previous_result is previous


@pytest.mark.parametrize("turn", [
    "كم بلغ معدل التضخم السنوي في السعودية عام 2024؟", "احسب نسبة الإيرادات غير النفطية إلى إجمالي الإيرادات عام 2023.",
    "ما أكثر خمس دول من حيث عدد السياح؟", "How much were Saudi FDI inflows in Q1 2023?", "وزارة الصحة كم عدد مستشفياتها؟",
])
def test_standalone_question_is_left_alone(turn):
    assert conversation.resolve(turn, [OPENING]) is None


def test_share_refers_to_the_last_group_mentioned():
    history = [OPENING, {"role": "user", "content": "وكم عدد الإناث منهم؟"},
               {"role": "user", "content": "وكم عدد السعوديات فقط؟"}]
    assert "السعوديات" in conversation.resolve("احسب نسبتهم من إجمالي الإناث.", history).text


async def test_calculation_uses_the_previously_cited_passage():
    source = {"document_id": "own", "chunk_index": 3, "page": 4}
    passage = {**source, "text": "الإناث 12,496,629 السعوديات 9,358,131 تعداد 2022", "document_title": "تعداد 2022"}
    history = [OPENING, {"role": "assistant", "content": "x", "sources": [source]}]
    generate = AsyncMock(return_value={
        "answer": "السعوديات 9,358,131 من 12,496,629 [Doc 1]. النسبة 74.9%."})
    with patch.object(rag, "hybrid_search", AsyncMock(return_value=[])), \
            patch.object(rag, "get_document_chunks", AsyncMock(return_value=[passage])) as load, \
            patch.object(rag, "generate_answer", generate):
        result = await rag.rag_query("احسب نسبتهم من إجمالي الإناث.", user_id="u1", history=history)
    load.assert_awaited_once_with("own", user_id="u1")
    assert "74.9%" in result["answer"] and result["sources"][0]["document_id"] == "own"


def test_source_question_names_the_page():
    assert rag.is_source_followup("ما اسم التقرير ورقم الصفحة التي استندت إليها؟")
    reply = rag._source_followup([{"document_id": "a", "document_title": "تعداد 2022", "page": 4}], "ar")
    assert "تعداد 2022 — ص. 4" in reply["answer"]


@pytest.mark.parametrize("question, matched", [
    ("ابحث عن أحدث خمسة تقارير صادرة عن الهيئة العامة للإحصاء حول سوق العمل.", True),
    ("latest 3 reports about inflation", True),
    ("كم عدد السكان وفق أحدث تقارير الهيئة؟", False),
    ("ما أحدث نسبة بطالة؟", False),
])
def test_listing_request_is_recognised_only_when_it_asks_for_reports(question, matched):
    from app.core.report_library import norm
    assert bool(report_listing._REQUEST.search(norm(question).replace("ة", "ه").strip(" ؟."))) is matched


def test_quarters_sort_by_period():
    assert report_listing._recency("نشرة الربع الثالث 2023", "") > report_listing._recency("نشرة الربع الأول 2023", "")
    assert report_listing._recency("نشرة 2024", "") > report_listing._recency("نشرة الربع الرابع 2023", "")


def test_ranking_words_are_not_search_terms():
    from app.core import page_index
    units = page_index.Query("ما أكثر خمس مناطق من حيث عدد السكان؟").units
    assert len(units) == 2
