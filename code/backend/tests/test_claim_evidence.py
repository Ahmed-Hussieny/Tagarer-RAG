from decimal import Decimal

from app.core import claim_evidence, page_evidence, rag


def test_english_and_arabic_explicit_units():
    assert claim_evidence.conflicts("Revenue was ٣٢ مليار ريال", ["Revenue was 32 million SAR."])
    assert claim_evidence.conflicts("Revenue was 32 million USD", ["Revenue was 32 million SAR."])
    assert not claim_evidence.conflicts("بلغت الإيرادات ٣٢ مليون ريال", ["Revenue was 32 million SAR."])


def test_same_table_other_year_cannot_support_a_value():
    source = "Actual revenues in million SAR\n| Indicator | 2022 | 2023 |\n| Revenue | 20 | 40 |"
    assert claim_evidence.conflicts("Revenue was 40 million SAR in 2022", [source])
    assert not claim_evidence.conflicts("Revenue was 40 million SAR in 2023", [source])
    context = rag.Context(source,"doc",0,0.8,source_page=17)
    assert rag._has_unsupported_numeric_claim("Revenue was 40 million SAR in 2022 [Doc 1].", "", [context])


def test_table_pages_require_repeated_header_and_keep_category_and_note():
    rows = list(claim_evidence.cells([
        (4,"تقديرات بالمليون\n| الفئة | 2024 | 2025P |\n| إناث سعوديات | 3* | 4 |"),
        (5,"| ذكور سعوديون | 9 | 10 |"),
        (6,"| الفئة | 2024 | 2025P |\n| إجمالي السكان | 15 | 16 |"),
    ]))
    assert [(x.page,x.year,x.value,x.basis) for x in rows] == [
        (4,"2024",Decimal("3"),"estimate"),(4,"2025",Decimal("4"),"forecast"),
        (6,"2024",Decimal("15"),""),(6,"2025",Decimal("16"),"forecast"),
    ]
    assert rows[0].group == "إناث سعوديات" and rows[0].footnote == "*"


def test_explicit_ratio_uses_stated_precision():
    assert claim_evidence.conflicts("17 ÷ 30 × 100 = 62.7%", ["17 and 30"])
    assert not claim_evidence.conflicts("17 ÷ 30 × 100 = 56.7%", ["17 and 30"])


def test_packing_reserves_distinct_pages_under_existing_budget():
    def row(page):
        return dict(document_id="d", chunk_index=page, source_page=page, evidence_candidate=True,
                    text="Sales for 2022 were 10 million SAR. " * 250)
    rows = page_evidence.pack([row(i) for i in range(1,8)],[row(11)],6)
    selected = page_evidence.contexts("Sales in 2022?",rows,budget=1500,
                                      count_tokens=rag.count_tokens,truncate=rag._truncate_to_tokens)
    _, ctx = rag.assemble_context(selected,1500)
    assert {c.source_page for c in ctx} >= {1,2,3,4}
    assert all("10 million SAR" in c.text for c in ctx)
