import pytest
from app.core import library_store as library, stat_index, table_research as research, indicators


def add(title, text):
    raw = f"<<<PAGE 8>>>\n{text}\n<<<END PAGE 8>>>"
    assert library.ingest([(title + ".txt", raw.encode())])[0]["status"] == "added"
    library.visibility("all", True, library.version(), True)
    return library.catalog(title, public=False)["items"][0]["id"]


def test_columns_preserve_header_order_and_sign():
    cells = list(
        stat_index.tables(
            "البيان | 2023 | 2022 | |---|---|---| | المبيعات | 28 | 22 | | المصروفات | (12) | (11) |"
        )
    )
    assert [(r[1], r[2], r[3]) for r in cells] == [
        ("المبيعات", "2023", "28"),
        ("المبيعات", "2022", "22"),
        ("المصروفات", "2023", "(12)"),
        ("المصروفات", "2022", "(11)"),
    ]
    assert research.numeric(cells[-1][3]) == -11


@pytest.mark.parametrize(
    "text",
    [
        "الربع الرابع | 2022 | 2021 | الإنتاج | 5 | 2 |",
        "السنة | 2022 | 2022 | السعر | 5 | 3 |",
        "2022 | 2021 | الاسم | 5 | |",
        "العنوان 2021 2022 2023 2024",
    ],
)
def test_unsafe_header(text):
    assert not list(stat_index.tables(text))


def test_visibility_and_revision():
    a = add("أول", "المبيعات (ريال) البيان | 2023 | 2022 | الإيرادات | 320 | 340 |")
    b = add("ثان", "المبيعات (ريال) البيان | 2023 | 2022 | الإيرادات | 900 | 340 |")
    stat_index.build()
    q = "كم بلغت «الإيرادات» عام 2023؟"
    result = research.columns(q, "ar", a)
    assert "320 ريال" in result["answer"] and "900" not in result["answer"]
    assert result["sources"][0]["page"] == 8
    assert research.columns(q, "ar", None) is None
    library.visibility(a, False, library.version())
    assert research.columns(q, "ar", a) is None
    stat_index.build()
    assert research.columns(q, "ar", a) is None
    assert "900" in research.columns(q, "ar", b)["answer"]


def test_projections_are_separate_and_never_cagr():
    a = add("سكان", "المملكة العربية السعودية التعداد السكاني (بالمليون) 2024P 28.1 2025P 30 2026P 33")
    b = add("آخر", "المملكة العربية السعودية التعداد السكاني (بالمليون) 2025P 40 2026P 42")
    q = "كم عدد سكان المملكة في عام 2026م؟ وكم نسبة النمو السنوية؟"
    assert research.population_query(q) and indicators.plan(q)
    stat_index.build()
    for indexed in (True, False):
        if not indexed:
            stat_index.path().unlink()
        r = research.projections(q, "ar", None)
        assert "توقعات" in r["answer"] and "10.00%" in r["answer"] and "5.00%" in r["answer"]
        assert [s["document_id"] for s in research.projections(q, "ar", a)["sources"]] == [a]
        assert [s["document_id"] for s in research.projections(q, "ar", b)["sources"]] == [b]


def test_no_population_for_subgroups():
    for q in [
        "كم عدد سكان مدينة الرياض في المملكة 2026؟",
        "ما عدد سكان المملكة المتحدة عام 2026؟",
        "ما عدد سكان المملكة من الشباب في 2026؟",
    ]:
        assert not research.population_query(q)


def test_period_prefix():
    assert (
        indicators.plan("ما معدل البطالة بين الشباب بالمملكة للربع الثالث من عام ٢٠٢٣؟").part
        == "الربع الثالث"
    )


def test_show_two_editions_without_inventing_revision():
    add("أول", "البيان (ريال) | 2022 | 2021 | الإيرادات | 25 | 20 |")
    add("ثان", "البيان (ريال) | 2023 | 2022 | الإيرادات | 30 | 26 |")
    with library.database() as db:
        db.execute("update docs set source='جهة واحدة'")
        db.commit()
    stat_index.build()
    r = research.columns("كم بلغت «الإيرادات» حسب جهة واحدة عام 2022؟", "ar", None)
    assert len(r["sources"]) == 2 and "25 ريال" in r["answer"] and "26 ريال" in r["answer"]


def test_flattened_demographic_table():
    row = "النوع | معدل الاختبار لكل 1000 فرد 2023 | 2022 | 2021 ذكور | 5 | 0 | - إناث | 6 | 1 | 2 الإجمالي | 5.5 | 0.5 | 2"
    from app.core.report_library import norm

    values = list(stat_index.tables(norm(row)))
    assert len(values) == 8
    assert ("2022", "0", "ذكور") in [v[2:5] for v in values]
    assert (
        research.table_unit("الطلب (مليون برميل يومياً) | التغيير (%) |", "بلد", "12") == "مليون برميل يوميًا"
    )


def test_causal_preposition_in_label():
    a = add(
        "مؤشرات",
        "النوع | عدد الإصابات بسبب الحوادث لكل 1000 فرد 2022 | 2021 | 2020 ذكور | 5 | 0 | - إناث | 6 | 1 | 2 الإجمالي | 5.5 | 0.5 | 2",
    )
    stat_index.build()
    r = research.columns("كم بلغ عدد الإصابات بسبب الحوادث للإناث عام 2021؟", "ar", a)
    assert "الإناث — 1" in r["answer"]
