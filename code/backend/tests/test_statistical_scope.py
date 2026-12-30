"""Entity types, computed rankings and disagreements between sources."""
import pytest

from app.core import page_index, places, rag, ranking, source_conflicts
from app.core.rag import Context

ARRIVALS = ("كانت منطقة الخليج المصدر الأول للسياح الوافدين من الخارج. أعداد السياح (بالآلاف) البحرين 3,393 الكويت 2,319 الإمارات 1,374 قطر 1,091 "
            "عُمان 455 الخليج العربي 8.6 مليون باكستان 2,470 إندونيسيا 1,777 الهند 1,693 آسيا والمحيط الهادئ 7.9 مليون مصر 2,589 الأردن 1,125")
REGIONS = ("عدد السكان لكل منطقة الحدود الشمالية 373,577 جوف 595,882 حائل 746,406 تبوك 886,036 القصيم 1,336,179 المدينة المنورة 2,137,983 "
           "الباحة 339,174 عسير 2,024,285 جازان 1,404,997 نجران 592,300 الشرقية 5,125,254 مكة 8,021,463 الرياض 8,591,748 هذا القطاع")
TOP_REGIONS = "ما أكثر خمس مناطق إدارية من حيث عدد السكان في السعودية؟"
TOP_COUNTRIES = "ما أكثر خمس دول من حيث عدد السياح الوافدين إلى السعودية؟"


def _row(text, title="تقرير 2023", page=7):
    return dict(document_id="d", document_name="f", document_title=title, chunk_index=0, source_page=page, text=text, publisher="", edition_year="")


def _rank(monkeypatch, question, *rows):
    monkeypatch.setattr(page_index, "ready", lambda: True)
    monkeypatch.setattr(page_index, "search", lambda *_args, **_kwargs: list(rows))
    result = ranking.answer(question, "ar")
    return result and [line.split(". ", 1)[1].split(":")[0] for line in result["answer"].splitlines() if line[:1].isdigit()]


def test_ranking_uses_every_group_of_the_chart(monkeypatch):
    assert _rank(monkeypatch, TOP_COUNTRIES, _row(ARRIVALS)) == ["البحرين", "مصر", "باكستان", "الكويت", "إندونيسيا"]


def test_ranking_of_regions_needs_all_thirteen(monkeypatch):
    assert _rank(monkeypatch, TOP_REGIONS, _row(REGIONS)) == ["الرياض", "مكة المكرمة", "المنطقة الشرقية", "المدينة المنورة", "عسير"]
    assert _rank(monkeypatch, TOP_REGIONS, _row(REGIONS.replace("نجران 592,300", ""))) is None


def test_ranking_needs_the_requested_indicator(monkeypatch):
    assert _rank(monkeypatch, TOP_REGIONS, _row(REGIONS.replace("عدد السكان لكل منطقة", "عدد المدارس لكل منطقة"))) is None
    assert _rank(monkeypatch, TOP_REGIONS + " عام 2016", _row(REGIONS)) is None


@pytest.mark.parametrize("question", ["ما أعلى خمس دول في معدل النمو؟", "ما أكثر خمس مدن سكانا؟", "كم عدد السكان؟"])
def test_other_questions_are_not_ranked(question):
    assert ranking.requested(question) is None


def _ctx(text, key, title="تقرير"):
    return Context(text=text, document_id=key, chunk_index=0, score=1.0, document_title=title)


def test_figure_of_another_country_is_rejected():
    page = _ctx("تطورات 2024: وفي الهند سجل معدل التضخم ارتفاعاً نسبته 5.6 في المئة. وفي السعودية بلغ 1.9 في المئة", "a")
    assert rag._check_claims("بلغ التضخم 5.6% في 2024 [Doc 1].", "التضخم في السعودية 2024؟", [page])[0].problem
    assert not rag._check_claims("بلغ التضخم 1.9% في 2024 [Doc 1].", "التضخم في السعودية 2024؟", [page])[0].problem
    assert not rag._check_claims("بلغ التضخم في الهند 5.6% في 2024 [Doc 1].", "التضخم 2024؟", [page])[0].problem
    assert not places.foreign("سوق قطر 0.16 تداول", "مؤشر تداول")
    assert not places.foreign("الكويت 40.2 قطر 52.9 السعوديه", "الناتج في السعودية")


OWN = "ارتفعت نسبة تملك الأسر السعودية للمساكن من 47% في عام 2016 إلى 65.4% بنهاية عام 2024، "


def test_two_targets_for_one_year_are_both_reported():
    contexts = [_ctx(OWN + "متخطياً بذلك المستهدف المرحلي لعام 2025 (الذي كان يتراوح بين 62% و63%)، ومقترباً من الهدف.", "a"),
                _ctx(OWN + "متجاوزة بذلك المستهدف المرحلي البالغ 64% للعام 2025 قبل موعده.", "b")]
    found = source_conflicts.find("بلغت 65.4% متجاوزة مستهدف 2025 البالغ 62% و63% [Doc 1].", contexts)
    assert len(found) == 1 and "62% و63% [Doc 1] مقابل 64% [Doc 2]" in found[0]
    assert source_conflicts.find("بلغت النسبة 65.4% [Doc 1].", contexts) == []
    assert not rag._has_unsupported_numeric_claim(found[0], "نسبة التملك", contexts)


def test_one_amount_in_two_scales_is_reported():
    contexts = [_ctx("سجل عام 2024م ارتفاعاً في حجم التمويل العقاري السكني الجديد المقدم من البنوك للأفراد، ليصل إلى 91 مليون ريال سعودي.", "a"),
                _ctx("في عام 2024 شهد التمويل العقاري السكني الجديد للأفراد المقدم من المصارف نمواً ليصل إلى نحو 91 مليار ريال سعودي", "b")]
    found = source_conflicts.find("بلغ التمويل 91 مليون ريال في 2024 [Doc 1].", contexts)
    assert len(found) == 1 and "91 مليون [Doc 1] مقابل 91 مليار [Doc 2]" in found[0]
    unrelated = [contexts[0], _ctx("بلغت صادرات النفط 91 مليار ريال في 2024", "b")]
    assert source_conflicts.find("بلغ التمويل 91 مليون ريال في 2024 [Doc 1].", unrelated) == []


def test_undated_table_is_dated_by_its_published_total_not_by_the_edition(monkeypatch):
    census = _row("أظهرت نتائج تعداد السعودية 2022 أن إجمالي عدد السكان بلغ 32,175,224 نسمة، بزيادة مقارنة بتعداد 2010.", "تعداد", 2)
    pages = [census]
    monkeypatch.setattr(page_index, "ready", lambda: True)
    monkeypatch.setattr(page_index, "search",
                        lambda question, *_a, **_k: pages if question.startswith("اجمالي") else [_row(REGIONS, "قطاع المطاعم · 2025")])
    answer = ranking.answer(TOP_REGIONS, "ar")
    assert "إجمالي 2022 المنشور 32,175,224 [2] بفارق 60 فقط" in answer["answer"] and len(answer["sources"]) == 2
    pages.clear()
    undated = ranking.answer(TOP_REGIONS, "ar")["answer"]
    assert "لا يذكر المصدر سنة البيانات" in undated and "عنوان التقرير 2025" not in undated
