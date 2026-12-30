"""Model answers recorded in production, checked against the text of the pages they cited."""
import pytest

from app.core import figure_check, page_index, rag
from app.core.rag import Context


def _ctx(text, title="تقرير", key="d"):
    return Context(text=text, document_id=key, chunk_index=0, score=1.0, document_title=title)


def _check(answer, question, contexts):
    corrections, notes = {}, []
    answer = rag.resolve_citations(answer, question, contexts)
    claims = rag._check_claims(answer, question, contexts, corrections=corrections, notes=notes)
    return [claim.supported for claim in claims], figure_check.describe(notes, "ar"), corrections


CENSUS = _ctx("تعداد 2022 الذكور 19,678,595 (%61.2) الإناث 12,496,629 (%38.8) السعوديين الإناث 9,358,131 (%49.8)")


def test_truncated_share_is_corrected_and_the_formula_gets_no_stray_source():
    culture = _ctx("بلغ عدد المستفيدين 100 فنان بنسبة إجمالي 61% في 2022", "الحالة الثقافية", "c")
    answer = ("عدد الإناث 12,496,629 [Doc 1]. عدد السعوديات 9,358,131 [Doc 1].\n"
              "نسبة السعوديات = (عدد السعوديات / إجمالي الإناث) × 100\n"
              "نسبة السعوديات = (9,358,131 / 12,496,629) × 100 ≈ 74.8%\nلذا النسبة حوالي 74.8%.")
    supported, _, corrections = _check(answer, "احسب نسبتهم 2022", [CENSUS, culture])
    assert all(supported) and corrections == {"74.8": "74.9"}
    assert "[Doc 2]" not in rag.resolve_citations(answer, "احسب نسبتهم 2022", [CENSUS, culture])
    assert not all(_check(answer.replace("74.8", "73.8"), "احسب", [CENSUS])[0])


def test_rounded_millions_may_be_written_out_but_not_invented():
    page = _ctx("بنسبة (74.2%) الرياض (8.6 مليون نسمة)، مكة المكرمة (8.0 مليون نسمة)، المنطقة الشرقية (5.1 مليون نسمة)", "تقرير السكان لعام 2022م")
    answer = "المناطق وفق تعداد 2022:\n• مكة المكرمة: 8,000,000 [Doc 1]\n• الشرقية: 5,100,000 [Doc 1]\n• عسير: 1,800,000 [Doc 1]"
    assert _check(answer, "أكثر المناطق سكانا؟", [page])[0] == [True, True, True, False]


def test_figure_moved_to_another_year_is_rejected():
    page = _ctx("ارتفع عدد السكان من 7,3 مليون في عام 1975م إلى نحو 25,37 مليون نسمة في عام 2009م.", "التقرير السنوي لعام 2010م")
    question = "كيف تغير السكان بين 2010 و2024؟"
    assert _check("في عام 2010 كان عدد السكان 25.37 مليون [Doc 1].", question, [page])[0] == [False]
    assert _check("في عام 2009 كان عدد السكان 25.37 مليون [Doc 1].", question, [page])[0] == [True]


def test_items_of_a_2024_list_cannot_carry_2023_figures_silently():
    page = _ctx("حقق قطاع النقل أعلى نمو في عام 2023م بنسبة 9.0%، يليه قطاع الأنشطة المالية بمعدل 7.1%.", "ملامح 2023 · 2024")
    answer = "الأعلى نموا عام 2024 هي:\n• النقل 9.0% في عام 2023 [Doc 1].\n• الأنشطة المالية 7.1% [Doc 1]."
    assert _check(answer, "أعلى القطاعات نموا عام 2024؟", [page])[0] == [True, True, False]


def test_sentence_left_without_its_subject_is_removed():
    page = _ctx("مؤشر أسعار العقارات للربع الرابع من عام 2023م سجل 0.2% ويعزى إلى ارتفاع القطاع السكني بنسبة 0.6% وانخفاض التجاري 0.5%")
    answer = "بلغ التغير في الربع الرابع من عام 2024 نحو 0.2% [Doc 1]. هذا الارتفاع نتيجة زيادة السكني بنسبة 0.6% [Doc 1]."
    assert _check(answer, "التغير في الربع الرابع من 2024؟", [page])[0] == [False, False]
    assert rag._keep_supported_claims(answer, "التغير في الربع الرابع من 2024؟", [page], "ar") is None


def test_neighbouring_cells_are_not_joined_into_one_number():
    page = _ctx("عدد الطلاب لعام 2022م الذكور الإناث البكالوريوس 469,164 564,998 1,034,162 الماجستير 49,502 54,403 103,905")
    answer = "البكالوريوس: 1,034,162 طالبًا، منهم 469,164 ذكور و564,998 إناث [Doc 1].\nهذه الأرقام تعكس الوضع في عام 2022."
    assert _check(answer, "كم عدد طلاب الجامعات؟", [page])[0] == [True, True]


def test_table_percentages_need_no_sign_beside_each_cell():
    page = _ctx("المرأة: معدلات المشاركة الاقتصادية 17.7 17.4 19.6 23.2 2016 2017 2018 2019")
    assert _check("ارتفعت المشاركة من 17.7% عام 2016 إلى 23.2% عام 2019 [Doc 1].", "منذ 2016؟", [page])[0] == [True]


def test_rate_per_thousand_and_mixed_units():
    pages = [_ctx("معدلات لكل عشرة آلاف نسمة عام 2018: الأطباء 31.4"), _ctx("و(2.32) طبيباً لكل ألف نسمة", key="e")]
    answer = "31.4 طبيبًا لكل 10,000 نسمة [Doc 1].\n2.32 طبيبًا لكل 1,000 نسمة [Doc 2].\nإذن المعدل يتراوح بين 2.32 و31.4 لكل ألف."
    assert _check(answer, "عدد الأطباء لكل ألف؟", pages)[0] == [True, True, False]


@pytest.mark.parametrize("page, answer, question, expected", [
    ("حققت رقماً قياسياً في إنفاق الزوار القادمين من الخارج؛ فقد سجل إنفاق السياح في عام 2024م نحو 153.6 مليار ريال",
     "إجمالي الإنفاق السياحي عام 2024 بلغ 153.6 مليار ريال [Doc 1].", "كم إجمالي الإنفاق السياحي عام 2024؟", "من الخارج"),
    ("شهدت المدن في الربع الثاني من عام 2024م نمواً في الصفقات جدة عدد المعاملات 9,392 القيمة 14.5 مليار",
     "في عام 2024 بلغت قيمة صفقات جدة 14.5 مليار [Doc 1].", "قارن بين الرياض وجدة عام 2024", "الربع الثاني"),
    ("واستمر النمو في عام 2024، ليصل معدل التملك إلى نحو 65.4% بنهاية العام",
     "من المتوقع أن تصل النسبة إلى 65.4% بنهاية 2024 [Doc 1].", "نسبة التملك؟", "وليست متوقعة"),
    ("معدل تضخم الرقم القياسي لأسعار الجملة 2024 الأول 3.7", "بلغ التضخم 3.7% في 2024 [Doc 1].", "التضخم 2024؟", "الجملة"),
])
def test_dropped_restriction_is_stated(page, answer, question, expected):
    supported, notes, _ = _check(answer, question, [_ctx(page)])
    assert supported == [True] and len(notes) == 1 and expected in notes[0]


@pytest.mark.parametrize("page, answer, question", [
    ("بلغ عدد السياح الوافدين من الخارج 27.4 مليون في 2023", "بلغ عدد السياح الوافدين 27.4 مليون في 2023 [Doc 1].", "السياح الوافدون 2023؟"),
    ("بلغ الناتج في الربع الأول من 2024 نحو 270.8 مليار", "بلغ الناتج في الربع الأول من 2024 نحو 270.8 مليار [Doc 1].", "الناتج 2024؟"),
    ("توقعات: يصل السكان إلى 39.4 مليون في 2030", "من المتوقع أن يصل السكان إلى 39.4 مليون في 2030 [Doc 1].", "سكان 2030؟"),
])
def test_complete_statement_gets_no_note(page, answer, question):
    assert _check(answer, question, [_ctx(page)])[1] == []


def test_trimmed_table_keeps_its_unit():
    text = "الإيرادات (مليون ريال) " + "بند آخر. " * 400 + "الإيرادات غير النفطية 457,728."
    unit = page_index._UNIT.search(text)
    assert unit[0] == "(مليون ريال)"


def test_quarter_named_before_a_group_of_figures_covers_the_group():
    page = _ctx("في الربع الثاني من عام 2024م الرياض 18,500 جدة 14.5 مليار ر.س وفي الربع الثالث من عام 2024م، استمر الطلب. الرياض عدد الصفقات 24,000")
    answer = "عام 2024:\n• جدة 14.5 مليار [Doc 1].\n• الرياض 24,000 صفقة [Doc 1]."
    notes = _check(answer, "قارن الرياض وجدة عام 2024", [page])[1]
    assert len(notes) == 2 and "14.5 في المصدر عن الربع الثاني" in notes[0] and "24,000 في المصدر عن الربع الثالث" in notes[1]


def test_annual_figure_after_a_quarter_is_not_marked_quarterly():
    page = _ctx("في الربع الرابع بلغ النمو 4.4% مقارنة بالعام السابق. وفي عام 2024 كاملا بلغ النمو 2.0%.")
    assert _check("بلغ النمو 2.0% في 2024 [Doc 1].", "النمو 2024؟", [page])[1] == []


def test_figures_with_the_same_restriction_share_one_note():
    page = _ctx("معدل تضخم أسعار الجملة 2024: 3.7 ثم 3.3")
    notes = _check("التضخم 3.7% و3.3% في 2024 [Doc 1].", "التضخم 2024؟", [page])[1]
    assert notes == ["الأرقام 3.7 و3.3 في المصدر عن أسعار الجملة، وليس أسعار المستهلك."] or notes == ["الأرقام 3.3 و3.7 في المصدر عن أسعار الجملة، وليس أسعار المستهلك."]


REGIONS = "ما أكثر خمس مناطق إدارية من حيث عدد السكان؟"


def test_city_inside_a_ranked_list_of_regions_is_flagged():
    page = _ctx("الرياض 8,591,748 مكة (8.0 مليون) الشرقية (5.1 مليون) المدينة (2.1 مليون) جدة 3,712,917")
    top = "• الرياض: 8,591,748 [Doc 1].\n• مكة: 8.0 مليون [Doc 1].\n• المدينة: 2.1 مليون [Doc 1]."
    assert _check(top, REGIONS, [page])[1] == []
    notes = _check(top + "\n• جدة: 3,712,917 [Doc 1].", REGIONS, [page])[1]
    assert len(notes) == 1 and "3,712,917" in notes[0]
    assert _check(top + "\n• جدة: 3,712,917 [Doc 1].", "اذكر سكان المدن", [page])[1] == []


def test_plain_inflation_question_prefers_consumer_prices():
    def score(question, text):
        query = page_index.Query(question)
        return page_index._score(query, [(1.0, 1)] * len(query.units), page_index.tokens(text), [], set(), False)[0]
    wholesale = "معدل تضخم الرقم القياسي لأسعار الجملة 2024 نسبة 3.3 و1.6"
    trade = "معدل التضخم في تجارة الجملة والتجزئة 2024 نسبة 3.3 و1.6"
    assert score("معدل التضخم 2024؟", wholesale) < score("معدل التضخم 2024؟", trade)
    assert not page_index.Query("تضخم أسعار الجملة 2024").consumer_prices
