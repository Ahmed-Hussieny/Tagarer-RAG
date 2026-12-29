from datetime import date
from app.core import economic_evidence as finance, research_flow


def test_gdp_chart_signed_and_contiguous():
    result = list(
        finance._gdp_series(
            "نمو إجمالي الناتج المحلي الحقيقي في المملكة7 (%) 2024 1.3 2023 0.8- 2022 7.5 2019 99"
        )
    )
    assert list(result[0]) == [2024, 2023, 2022]
    assert str(result[0][2023]) == "-0.8"
    assert not list(finance._gdp_series("معدل نمو الاستثمار الأجنبي 2024 1.3 2023 0.8-"))


def test_horizon_excludes_stale_or_undated_evidence():
    old = {
        "document_id": "old",
        "chunk_index": 0,
        "edition_year": "2016",
        "text": "المخاطر الاقتصادية المستقبلية",
    }
    new = {**old, "document_id": "new", "edition_year": str(date.today().year)}
    undated = {**old, "document_id": "unknown", "edition_year": ""}
    q = "ما أبرز المخاطر الاقتصادية خلال السنوات الخمس المقبلة؟"
    assert research_flow.forward_risk(q) and research_flow.analytical(q)
    assert research_flow._rank(q, [old, undated, new], horizon=True) == [new]


def test_future_population_abstention_specific():
    lines, sources = finance._population(
        "كم بلغ العدد الفعلي لسكان المملكة عام 2040؟", None, True, date(2026, 1, 1)
    )
    assert "لم يبدأ" in lines[0] and not sources


def test_latest_jobs_prefers_period_over_edition(monkeypatch):
    def row(year, quarter, value, previous, edition):
        return dict(
            doc="a",
            page=3,
            part=1,
            source="وزارة الاقتصاد والتخطيط",
            year=edition,
            body=f"تراجع معدل البطالة بين السعوديين في الربع {quarter} من عام {year}م إلى {value}% مقارنة بـ {previous}% في الربع المماثل من عام {year - 1}م.",
        )

    earlier = row(2024, "الثالث", "7.8", "8.6", "2026")
    newer = row(2025, "الأول", "6.3", "7.6", "2025")
    monkeypatch.setattr(finance, "_rows", lambda *_: [earlier, newer])
    lines, sources = finance._jobs("ما احدث معدل للبطالة بين السعوديين مقارنة بالعام السابق؟", None, True)
    assert sources[0].row == newer
    assert finance._jobs("ما احدث معدل بطالة للسعوديين موثق في المكتبة؟", None, True)[1][0].row == newer
    assert "6.3%" in lines[0] and "-1.3" in lines[-1]
    assert finance._jobs("ما احدث توقع لمعدل البطالة بين السعوديين؟", None, True) is None


def test_housing_retrieval_rejects_generic_feasibility_passages():
    q = "أعد دراسة عن سوق الإسكان في المملكة تشمل العرض والطلب"
    assert len(research_flow.research_queries(q)) == 5
    generic = {
        "document_id": "generic",
        "chunk_index": 0,
        "text": "خطوات إعداد دراسة الجدوى تشمل تحليل الطلب والعرض",
    }
    housing = {
        "document_id": "housing",
        "chunk_index": 0,
        "text": "بلغ الطلب على الوحدات السكنية في السعودية مستوى مرتفعًا",
    }
    assert research_flow._rank(q, [generic, housing], housing=True) == [housing]
