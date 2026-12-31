"""Faults found by the first live run: right answers the checks refused, and a wrong one they let through."""
from app.core import figure_check, library_store, page_index, rag, source_conflicts
from app.core.rag import Context
from tests.test_page_index import index, publish  # noqa: F401


def _ctx(text, title="تقرير", key="d"):
    return Context(text=text, document_id=key, chunk_index=0, score=1.0, document_title=title)


def _ok(answer, question, *contexts):
    return [claim.supported for claim in rag._check_claims(answer, question, list(contexts))]


def test_country_name_inside_the_vision_title_is_not_a_year():
    page = _ctx("تحقيق رؤية المملكة العربية السعودية 2030 في توطين الوظائف بنسبة سعودة بلغت 94.5 %. وختاما", "التقرير السنوي لشركة الإنماء للاستثمار لعام 2021م")
    question = "كم نسبة السعودة في شركة الإنماء للاستثمار عام 2021؟"
    assert _ok("بلغت نسبة السعودة في الشركة عام 2021م 94.5%. [Doc 1]", question, page) == [True]
    assert _ok("بلغت نسبة السعودة في الشركة عام 2021م 95.4%. [Doc 1]", question, page) == [False]


def test_plus_between_two_figures_is_an_operation_not_a_sign():
    inbound = _ctx("بلغ إنفاق السياحة الوافدة 103.4 مليار ريال سعودي في 2019", key="a")
    local = _ctx("بلغ إنفاق الرحلات السياحية المحلية 61.21 مليار ريال سعودي في 2019", key="b")
    first = "إنفاق السياحة الوافدة 103.4 مليار ريال والمحلية 61.21 مليار ريال في 2019 [Doc 1] [Doc 2].\n"
    total = "المجموع للوافدة والمحلية {} مليار ريال سعودي، وذلك بجمع 103.4 + 61.21 [Doc 1] [Doc 2]."
    assert _ok(first + total.format("164.61"), "كم بلغ الإنفاق عام 2019؟", inbound, local) == [True, True]
    assert _ok(first + total.format("165.61"), "كم بلغ الإنفاق عام 2019؟", inbound, local) == [True, False]
    fell = _ctx("معدل النمو في 2020 بلغ 4.1%")
    assert _ok("بلغ التغير -4.1% في 2020 [Doc 1].", "كم التغير في 2020؟", fell) == [False]


def test_rate_may_be_restated_per_thousand():
    page = _ctx("معدلات الموارد البشرية لكل عشرة آلاف نسمة عام 2018م: الأطباء (يشمل أطباء الأسنان): 31.4 الصيادلة: 8.7")
    question = "كم عدد الأطباء لكل ألف نسمة؟"
    said = "معدل الأطباء مع أطباء الأسنان عام 2018: 31.4 لكل 10 آلاف نسمة، وهذا يعادل {} لكل ألف نسمة بعد القسمة على 10. [Doc 1]"
    assert _ok(said.format("3.14"), question, page) == [True]
    assert _ok(said.format("3.41"), question, page) == [False]
    assert _ok("معدل الأطباء 31.4 لكل ألف نسمة عام 2018 [Doc 1].", question, page) == [False]


BUDGET = ("أبرز المؤشرات الاقتصادية النمو 2024م تقديرات ميزانية 2024** الفعلي* نمو إجمالي الناتج المحلي الحقيقي 4.4% 2.0% "
          "إجمالي الناتج المحلي الإسمي (مليار ريال) 4,261 4,649 التضخم 2.2% 1.7% * المصدر")


def test_budget_estimate_is_not_given_as_the_outcome():
    question = "ما نمو الناتج المحلي الحقيقي عام 2024؟"
    assert _ok("بلغ نمو الناتج المحلي الحقيقي في 2024 نحو 4.4% [Doc 1].", question, _ctx(BUDGET)) == [False]
    assert _ok("بلغ نمو الناتج المحلي الحقيقي في 2024 نحو 2.0% [Doc 1].", question, _ctx(BUDGET)) == [True]
    assert _ok("بلغ النمو الحقيقي 2.0% في 2024، مقابل تقدير الميزانية البالغ 4.4% [Doc 1].", question, _ctx(BUDGET)) == [True]
    assert not figure_check.budgeted("4649", "بلغ الناتج الاسمي 4,649 مليار ريال", [(BUDGET, "")], rag._printed_figures)


def test_quarter_above_its_year_reveals_a_misprinted_unit():
    answer = "بلغ التمويل في عام 2024 نحو 91.06 مليون ريال [Doc 2].\n\nوبلغ في الربع الأول من 2024 نحو 22,103 مليون ريال [Doc 1]."
    line, = source_conflicts.part_above_whole(answer)
    assert "91.06 مليون [Doc 2]" in line and "22,103 مليون [Doc 1]" in line
    assert source_conflicts.part_above_whole(answer.replace("91.06 مليون", "91.06 مليار")) == []
    assert source_conflicts.part_above_whole(answer.replace("عام 2024", "عام 2023")) == []


def test_offers_with_figures_or_in_another_language_are_dropped():
    fact = "بلغ العدد 100 [Doc 1]."
    assert rag._without_offers(fact + "\n\nIf you want, I can also list ترتيب أكبر 8 جنسيات.") == fact
    assert rag._without_offers(fact + "\n\nإذا أردت، أستطيع أن أذكر لك أرقام 2021.") == fact
    kept = fact + "\n\nإذا أردت، أستطيع تلخيص التقرير."
    assert rag._without_offers(kept) == kept and rag._without_offers("إذا أردت، أستطيع أن أذكر 2021.")


def test_copy_of_a_published_report_gets_its_page(index):  # noqa: F811
    words = " ".join(f"كلمة{n}" for n in range(60))
    ident = publish("a.txt", "تقرير الطاقة", [(1, "مقدمة عامة عن التقرير"), (2, f"بلغ الإنتاج 490 مليار متر مكعب {words}")])
    copy = dict(document_id="native", chunk_index=7, document_title="تقرير الطاقة", text=f"490 مليار متر مكعب {words}", retrieval_score=0.6)
    row, = library_store.with_pages([copy])
    assert (row["document_id"], row["source_page"], row["copy_of"], row["text"]) == (ident, 2, "native", copy["text"])
    other = dict(copy, text=" ".join(f"نص{n}" for n in range(60)))
    private = dict(copy, document_title="ملف خاص")
    assert library_store.with_pages([other, private]) == [other, private]
    assert library_store.visibility(ident, False, library_store.version()) == 1
    assert library_store.with_pages([copy]) == [copy]


def test_one_members_value_is_not_the_gcc_total():
    table = _ctx("الناتج المحلي بالأسعار الثابتة الربع الرابع 2021م مليار دولار أمريكي السعودية 188.1 KSA قطر 45.7 Qatar", "الناتج في مجلس التعاون 2021")
    page = Context(text="GDP at Constant Prices, Q4-2021 188.1 مليار دولار أمريكي", document_id="d", chunk_index=1, score=1.0, document_title="الناتج في مجلس التعاون 2021")
    question = "What was the GCC GDP at constant prices in the fourth quarter of 2021?"
    assert _ok("The GCC GDP at constant prices in Q4 2021 was 188.1 billion US dollars. [Doc 2]", question, table, page) == [False]
    assert _ok("Saudi GDP at constant prices in Q4 2021 was 188.1 billion US dollars. [Doc 2]", question, table, page) == [True]


def test_grouped_amount_in_a_table_is_not_a_year():
    table = _ctx("Population 2018م No. البيان الجملة 2,022 2,579,236 الإجمالي إناث Females 14,172,704 21,624,412", "الكتاب الإحصائي لعام 2018م")
    assert _ok("بلغ عدد الإناث في عام 2018 21,624,412 نسمة [Doc 1].", "كم عدد الإناث في 2018؟", table) == [True]


def test_copy_that_runs_over_a_page_break_keeps_both_pages(index):  # noqa: F811
    first, second = (" ".join(f"{name}{n}" for n in range(70)) for name in ("أول", "ثان"))
    publish("a.txt", "تقرير الطاقة", [(4, first), (5, second + " بنسبة سعودة بلغت 94.5 %")])
    text = " ".join(first.split()[30:]) + "\n" + second + " بنسبة سعودة بلغت 94.5 %"
    rows = library_store.with_pages([dict(document_id="native", chunk_index=7, document_title="تقرير الطاقة", text=text, retrieval_score=0.6)])
    assert [row["source_page"] for row in rows] == [4, 5] and "94.5" in rows[1]["text"] and "94.5" not in rows[0]["text"]


MORTGAGES = ("التمويل العقاري السكني الجديد للأفراد حجم التمويل الأراضي الشقق الفترة Period ( مليون ريال ) 2021 152,541 27,948 28,401 "
             "2022 120,274 9,066 27,239 2023 77,739 4,161 20,245 Q1 2022 36,210 4,206 6,559")


def test_figure_belongs_to_the_year_of_its_table_row():
    page, question = _ctx(MORTGAGES, "النشرة الإحصائية لشهر مارس 2024م"), "ما حجم التمويل العقاري السكني الجديد للأفراد عام 2024؟"
    assert _ok("في عام 2024 بلغ التمويل العقاري 77,739 مليون ريال [Doc 1].", question, page) == [False]
    assert _ok("في عام 2023 بلغ التمويل العقاري 77,739 مليون ريال [Doc 1].", question, page) == [True]
    repeated = "في عام 2024 بلغ التمويل العقاري 77,739 مليون ريال [Doc 1].\n\nوالإجمالي 77,739 مليون ريال [Doc 1]."
    assert _ok(repeated, question, page) == [False, False]
    columns = _ctx("البيان 2021 2022 2023 2024 الرياض 100 200 300 450 جدة 90 80 70 60", "تقرير")
    assert _ok("بلغ العدد في الرياض عام 2024 نحو 450 [Doc 1].", "كم العدد عام 2024؟", columns) == [True]


def test_attached_prepositions_do_not_become_search_terms():
    def words(question):
        return [phrase[0] for unit in page_index.Query(question).units for phrase in unit]
    assert "بعام" not in words("كم بلغت الأصول المدارة بنهاية 2022 مقارنة بعام 2021؟") and "وما" not in words("كم العدد وما الترتيب؟")
    assert "deficit" in words("فائض 2018 مقارنة بعجز 2017") and "بنك" in words("كم فرع لدى بنك الرياض؟")


def test_copies_of_reports_do_not_crowd_out_pages_but_private_files_keep_their_place():
    pages = [dict(document_id="lib", source_page=n, chunk_index=n) for n in range(1, 11)]
    copies = [dict(document_id="lib", source_page=n, chunk_index=n, copy_of="x") for n in range(51, 60)]
    private = [dict(document_id="mine", source_page=None, chunk_index=n) for n in range(4)]
    assert [row["source_page"] for row in page_index.merge(pages, copies, 10)] == [*range(1, 11), 51, 52, 53]
    mixed = page_index.merge(pages, [*copies, *private], 10)
    assert [row["document_id"] for row in mixed[:10]].count("mine") == 4 and mixed[2]["document_id"] == "mine"
    assert page_index.merge([], private, 10) == private


def test_quarter_code_and_written_calculations():
    page = _ctx("سجلت تدفقات الاستثمار الأجنبي المباشر ارتفاعا في الربع الأول من العام 2023م حيث بلغت حوالي 8.1 مليار ريال.", "راصد الربع الثاني لعام 2023م")
    question = "How much were Saudi FDI inflows in Q1 2023?"
    assert _ok("FDI inflows in Q1 2023 were about 8.1 billion riyals. [Doc 1]", question, page) == [True]
    assert _ok("FDI inflows in Q3 2023 were about 8.1 billion riyals. [Doc 1]", question, page) == [False]
    imports = _ctx("واردات المملكة من الولايات المتحدة مليون ريال: 21,580.2 في عام 2000 و52,769 في عام 2010")
    said = "بلغت 52,769 مليون ريال في 2010 و21,580.2 مليون ريال في 2000 [Doc 1].\nأي أنها كانت أعلى بنحو {} مليون ريال (52,769 − 21,580.2) [Doc 1]."
    assert _ok(said.format("31,188.8"), "كم الواردات من الولايات المتحدة؟", imports) == [True, True]
    assert _ok(said.format("32,188.8"), "كم الواردات من الولايات المتحدة؟", imports) == [True, False]
    women = _ctx("شكلت الإناث 38.6% من إجمالي السكان البالغ 56,003,014 نسمة في 2018")
    said = "عدد الإناث نحو {} مليون، وذلك بحساب 38.6% من إجمالي السكان البالغ 56,003,014 نسمة [Doc 1]."
    assert _ok(said.format("21.6"), "كم عدد الإناث؟", women) == [True]
    assert _ok(said.format("22.6"), "كم عدد الإناث؟", women) == [False]


def test_a_written_addition_of_printed_figures_is_a_calculation():
    page = _ctx("عدد الطلاب 2022: 291,502 128,880 420,382 469,164 564,998 1,034,162 49,502 54,403 103,905 6,904 6,375 13,279")
    total = "بلغ عدد الطلاب {} في 2022، محسوب من جمع الفئات: 420,382 + 1,034,162 + 103,905 + 13,279 [Doc 1]."
    assert _ok(total.format("1,571,728"), "كم عدد الطلاب؟", page) == [True]
    assert _ok(total.format("1,571,828"), "كم عدد الطلاب؟", page) == [False]
    assert _ok("الذكور: 817,072 = 291,502 + 469,164 + 49,502 + 6,904 [Doc 1].", "كم عدد الطلاب؟", page) == [True]
    assert _ok("المجموع 800,000 = 291,502 + 508,498 [Doc 1].", "كم عدد الطلاب؟", page) == [False]  # a term nobody printed


def test_count_from_a_rounded_percentage_is_given_as_an_estimate():
    page = _ctx("الإناث %38.6 الذكور %61.4 إجمالي عدد السكان في دول مجلس التعاون 56,003,014 نسمة 2018م")
    question = "كم عدد الإناث في دول مجلس التعاون في 2018؟"
    draft = "إجمالي السكان 56,003,014 نسمة ونسبة الإناث 38.6%؛ وبناءً على ذلك فإن عدد الإناث يساوي {} نسمة. [Doc 1]"
    review = rag._review(draft.format("21,617,162"), question, [page])  # the model's own product is off by one
    assert not review.rejected and "يساوي نحو 21.6 مليون نسمة" in review.answer and "56,003,014" in review.answer
    assert rag._review(draft.format("21,900,000"), question, [page]).rejected
    printed = _ctx("الإناث 38.6% من 56,003,014 نسمة، وعددهن 21,624,412 نسمة في 2018")
    assert "21,624,412" in rag._review("عدد الإناث 21,624,412 من 56,003,014، أي 38.6% [Doc 1].", question, [printed]).answer
    assert "about 21.6 million" in figure_check.rounded_estimates("38.6% of 56,003,014 is 21,617,163 people", {"56003014", "38.6"})


def test_the_sentence_that_says_what_is_missing_survives_a_rejected_one():
    page = _ctx("تعداد 2022: إجمالي السكان 32,175,224 نسمة، الإناث السعوديات 9,358,131")
    answer = ("لا أستطيع مقارنة ذلك بعام 2024 من هذه الوثائق.\n\nعدد السعوديات 9,358,131 في 2022 [Doc 1].\n\n"
              "بلغ عددهن 9,700,000 في 2023 [Doc 1].")
    kept = rag._keep_supported_claims(answer, "قارن ذلك بعام 2024.", [page], "ar")
    assert kept.startswith("لا أستطيع مقارنة ذلك") and "9,700,000" not in kept


def test_wording_of_the_request_and_an_open_period_do_not_choose_the_pages():
    study = page_index.Query("أعد دراسة عن فرص الاستثمار في الرعاية الصحية، مدعومة بالإحصائيات والتقارير الرسمية")
    assert not {"دراس", "مدعوم", "رسم", "اعد"} & {form[0][0] for form in study.units}
    since = page_index.Query("كيف تغيرت مشاركة المرأة منذ عام 2016؟")
    assert since.latest and not since.years and page_index.Query("What changed since 2016?").latest
    assert page_index.Query("ما التغير بين 2016 و2020؟").years == ("2016", "2020")


def test_an_organisation_is_found_by_its_other_name():
    units = page_index.Query("ما نسبة المشاريع التي نفذتها الأونروا؟").units
    assert any(("unrwa",) in unit for unit in units)


def test_saying_that_the_asked_year_is_missing_is_not_a_figure_to_verify():
    page = _ctx("أهم النتائج: إجمالي السكان 32,175,224 نسمة، عام 2022")
    answer = "لا أستطيع المقارنة بعام 2024 لأن الوثيقة لا تتضمن رقمًا لذلك العام. [Doc 1]\n\nبلغ السكان 32,175,224 نسمة عام 2022. [Doc 1]"
    review = rag._review(answer, "قارن ذلك بعام 2024.", [page])
    assert not review.rejected and "لا أستطيع المقارنة" in review.answer
    assert rag._review("لا يمكن إغفال أن السكان بلغوا 35,300,000 عام 2024 [Doc 1].", "قارن ذلك بعام 2024.", [page]).rejected
    assert rag._review("بلغ التعداد ذروته في 2024 [Doc 1].", "قارن ذلك بعام 2024.", [page]).rejected


def _reject(answer, question, *pages):
    return [claim.problem for claim in rag._review(answer, question, list(pages)).rejected]


def test_a_written_calculation_is_checked_step_by_step():
    page = _ctx("إيرادات عام 2023: الإيرادات غير النفطية 457.7 مليار ريال، إجمالي الإيرادات 1,212.3 مليار ريال، بنسبة 37.8%")
    question = "احسب نسبة الإيرادات غير النفطية إلى إجمالي الإيرادات عام 2023."
    answer = "بلغت النسبة 37.8%، محسوبة من 457.7 مليار ريال ÷ 1,212.3 مليار ريال = {}. [Doc 1]"
    assert not _reject(answer.format("0.3776"), question, page)
    assert _reject(answer.format("0.3876"), question, page) and _reject(answer.format("0.3781"), question, page)
    page = _ctx("عدد من ليست لديهم حسابات بنكية 6.9 مليون شخص يشكلون 28% من البالغين، ومن يملكون حسابات 72% من البالغين")
    answer = "العدد نحو {} مليون بالغ، بالحساب: 6.9 ÷ 0.28 ≈ 24.6 مليون، ثم 24.6 × 0.72 ≈ {} مليون، حيث النسبة 72% مقابل 28%. [Doc 1]"
    assert not _reject(answer.format("17.7", "17.7"), "كم شخص يملك حسابا بنكيا؟", page)
    assert _reject(answer.format("19.7", "19.7"), "كم شخص يملك حسابا بنكيا؟", page)


def test_a_total_may_come_before_the_sentence_that_adds_it_up():
    page = _ctx("طلاب التعليم العالي 2022: قصير الأمد 420,382، البكالوريوس 1,034,162، الماجستير 103,905، الدكتوراه 13,279")
    question = "كم عدد طلاب التعليم العالي في 2022؟"
    answer = "عدد الطلاب في 2022 هو {} طالبًا. ويُستخرج هذا العدد بجمع 420,382 قصير الأمد و1,034,162 بكالوريوس و103,905 ماجستير و13,279 دكتوراه. [Doc 1]"
    assert not _reject(answer.format("1,571,728"), question, page)
    assert _reject(answer.format("1,671,728"), question, page)
    joined = "العدد {} طالبًا في 2022، وهو ناتج جمع 420,382 و1,034,162 و103,905 و13,279. [Doc 1]"
    assert not _reject(joined.format("1,571,728"), question, page) and _reject(joined.format("1,571,828"), question, page)


def test_the_year_in_a_report_name_does_not_date_its_figures():
    page = _ctx("بتاريخ 17/10/2019 وقعت الشركة اتفاقية تسهيلات بإجمالي 70 مليون ريال لمشروع المواقف الذكية", title="التقرير السنوي لشركة باتك لعام 2020م")
    question = "كم قيمة التسهيلات لمشروع المواقف الذكية؟"
    assert not _reject("ففي تقرير 2020م ذُكر أن الشركة وقعت تسهيلات بإجمالي 70 مليون ريال [Doc 1].", question, page)
    assert _reject("وقعت الشركة في عام 2020 تسهيلات بإجمالي 70 مليون ريال [Doc 1].", question, page)
    assert _reject("ففي تقرير 2021م ذُكر أن الشركة وقعت تسهيلات بإجمالي 70 مليون ريال [Doc 1].", question, page)
    assert _reject("ففي تقرير 2020م ذُكر أن الشركة وقعت تسهيلات بإجمالي 79 مليون ريال [Doc 1].", question, page)


def test_an_english_answer_may_name_the_countries_of_an_arabic_table():
    page = _ctx("الناتج المحلي بالأسعار الثابتة، الربع الرابع 2021، مليار دولار: السعودية 188.1 قطر 45.7 البحرين 8.6")
    question = "What was the GDP at constant prices in the fourth quarter of 2021?"
    assert not _reject("In Q4 2021: Saudi Arabia 188.1 billion USD, Qatar 45.7 billion USD [Doc 1].", question, page)
    assert _reject("In Q4 2021 the figure was 45.7 billion USD [Doc 1].", question, page)


def test_a_condition_without_its_conclusion_is_not_kept():
    page = _ctx("6.9 مليون شخص يشكلون 28% من البالغين")
    assert rag._supported_opening("إذا استخدمنا الرقم 6.9 مليون بالغ وهم 28% من البالغين، فإن العدد يكون 19.9 مليون [Doc 1].", "كم؟", [page]) == ""


def test_a_marker_that_points_at_the_wrong_passage_is_moved_to_the_one_that_prints_the_figure():
    census = _ctx("إجمالي عدد السكان في السعودية 32,175,224 نسمة عام 2022", key="a")
    sexes = _ctx("الإناث السعوديات 9,358,131 عام 2022", key="b")
    line = "إجمالي عدد السكان في السعودية | {} | 2022 | [Doc 2]"
    assert "[Doc 1]" in rag.resolve_citations(line.format("32,175,224"), "اعرض النتائج", [census, sexes])
    assert "[Doc 2]" in rag.resolve_citations(line.format("33,175,224"), "اعرض النتائج", [census, sexes])
    right = "عدد السعوديات | 9,358,131 | 2022 | [Doc 2]"
    assert rag.resolve_citations(right, "اعرض النتائج", [census, sexes]) == right


def test_pages_of_the_wording_search_never_replace_an_indexed_page():
    def row(name, page, **more):
        return dict(document_id=name, source_page=page, chunk_index=page, text="نص " * 40, document_title=name, **more)
    pages = [row("p", n) for n in range(1, 11)]
    merged = page_index.merge(pages, [], 10, [row("p", 3), row("s", 1), row("s", 2), row("s", 3)])
    assert merged[:10] == pages and [(r["document_id"], r["source_page"]) for r in merged[10:]] == [("s", 1), ("s", 2)]
    assert page_index.shorten(merged, 8)[-2:] == merged[10:] and len(page_index.shorten(merged, 8)) == 10


def test_statements_that_a_year_is_missing_or_not_used_stand():
    page = _ctx("معدل النمو السنوي للسكان 2.38 في المئة عام 2020")
    question = "إذا استمر معدل نمو السكان المسجل عام 2024، فكم سيبلغ العدد؟"
    for sentence in ("أما عام 2024 فلا تتوافر له قيمة مرصودة [Doc 1].", "هذا التقدير ليس مبنيا على معدل 2024 [Doc 1].",
                     "It does not provide a figure for 2027 [Doc 1]."):
        assert not _reject(sentence, question, page), sentence
    assert _reject("لا يقل العدد عن 36,100,000 نسمة عام 2024 [Doc 1].", question, page)


def test_the_estimate_may_stand_in_the_sentence_after_its_inputs():
    page = _ctx("%38.6 إناث 56,003,014 نسمة إجمالي عدد السكان 2018م")
    draft = "إجمالي السكان 56,003,014 نسمة ونسبة الإناث 38.6% في 2018. [Doc 1]\n\nوبناءً على ذلك يبلغ عدد الإناث تقريبًا 21,617,162 نسمة. [Doc 1]"
    review = rag._review(draft, "كم عدد الإناث في 2018؟", [page])
    assert not review.rejected and "21.6 مليون" in review.answer


def test_a_footnote_number_does_not_hide_the_year():
    def page(text):
        return rag.assemble_context([dict(document_id="d", chunk_index=0, text=text, document_title="t")])[1]
    text = "In 2025, Deloitte forecasts that 25% of companies will launch pilots, growing to 50% in 2027.7 Agency in AI has evolved"
    assert not _reject("It is expected to grow to 50% in 2027 [Doc 1].", "What share in 2025?", *page(text))
    assert _reject("It is expected to grow to 50% in 2028 [Doc 1].", "What share in 2025?", *page(text))
    assert page("revenue of 2027.7 Million")[0].text == "revenue of 2027.7 Million"


def test_two_figures_of_another_page_move_the_marker():
    first = _ctx("انخفاض بنسبة 7% في النصف الأول من عام 2024", title="تقرير الاستثمار الجريء لعام 2024م", key="r")
    chart = Context(text="H1'23 $443M 65 H1'24 $412M 63", document_id="r", chunk_index=5, score=1.0, document_title="تقرير الاستثمار الجريء لعام 2024م")
    said = "تراجعت من 443 مليون دولار إلى 412 مليون دولار، أي بانخفاض قدره 31 مليون دولار [Doc 1]."
    assert "[Doc 2]" in rag.resolve_citations(said, "كم انخفضت؟", [first, chart])
    assert "[Doc 1]" in rag.resolve_citations(said.replace("443", "453"), "كم انخفضت؟", [first, chart])


def test_people_left_out_of_a_total_do_not_own_it():
    page = _ctx("الإناث المواطنات 49.9% في 2023م (لا تشمل الإمارات وقطر) ارتفعت نسبة غير المواطنين تدريجياً لتصل إلى 46% في 2023م")
    question = "كم نسبة غير المواطنين من سكان دول مجلس التعاون في 2023؟"
    review = rag._review("بلغت نسبة غير المواطنين 46% في 2023م [Doc 1].", question, [page])
    assert not review.rejected and "46% في 2023م (لا تشمل الإمارات وقطر) [Doc 1]" in review.answer
    told = "بلغت نسبة غير المواطنين 46% في 2023م، ولا تشمل الإمارات وقطر [Doc 1]."
    assert rag._review(told, question, [page]).answer == told


def test_every_marker_after_a_full_stop_belongs_to_its_sentence():
    growth, amount = _ctx("نما الناتج 1.3% في 2024", key="a"), _ctx("بلغ الناتج 4,649 مليار ريال و4,261 مليار ريال في 2024", key="b")
    said = "نما الناتج 1.3% وبلغ 4,649 مليار ريال مقابل 4,261 مليار ريال في 2024. [Doc 1] [Doc 2]"
    assert rag.resolve_citations(said, "كم نما الناتج؟", [growth, amount]) == said.replace(". [Doc 1] [Doc 2]", " [Doc 1] [Doc 2].")


def test_a_failed_addition_to_a_complete_answer_is_dropped_quietly():
    page = _ctx("انخفضت القيمة بنسبة 7% في النصف الأول من عام 2024")
    question = "كم انخفضت قيمة الاستثمار الجريء في النصف الأول 2024؟"
    lead, extra = "انخفضت القيمة بنسبة 7% في النصف الأول من عام 2024 [Doc 1].", "وبلغت 999 مليون دولار [Doc 1]."
    kept = rag._keep_supported_claims(f"{lead}\n\n{extra}", question, [page], "ar")
    assert kept == lead
    assert "لم أتمكن" in rag._keep_supported_claims(f"{lead}\n\n{extra}", question + " وكم بلغت؟", [page], "ar")
    assert not rag._answered_first(rag._check_claims(f"{extra}\n\n{lead}", question, [page]), question)
    older = _ctx("انخفضت القيمة بنسبة 7% في عام 2023")
    assert not rag._answered_first(rag._check_claims("انخفضت القيمة بنسبة 7% في عام 2023 [Doc 1].", question, [older]), question)
