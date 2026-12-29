from unittest.mock import AsyncMock

import pytest

from app.core import library_store, rag
from app.core.research import plan_research, select_evidence


def row(document, text, *, publisher="", year="2025", score=0.8):
    return {
        "document_id": document, "document_title": document, "chunk_index": 1,
        "text": text, "publisher": publisher, "edition_year": year,
        "retrieval_score": score, "source_page": 7,
    }


def test_plan_separates_measures_and_years():
    facets = plan_research("كم عدد سكان المملكة ونسبة النمو في 2022 و2023؟")
    assert [(facet.measure, facet.year) for facet in facets] == [
        ("population", "2022"), ("population_growth", "2022"),
        ("population", "2023"), ("population_growth", "2023"),
    ]
    assert all(facet.country == "السعودية" for facet in facets)
    assert plan_research("كم عدد سكان المملكة المتوقع في 2026؟") == []
    assert plan_research("قارن عدد السكان في 2018 و2019 و2020 و2021 و2022") == []


def test_balanced_comparison_does_not_use_the_catalog_year_or_a_forecast():
    facets = plan_research("قارن النمو الاقتصادي للمملكة في النصف الأول 2022 وفي عام 2023")
    assert [(facet.period, facet.year) for facet in facets] == [("النصف الأول", "2022"), ("العام الكامل", "2023")]
    assert all(facet.country == "السعودية" for facet in facets)
    h1 = row("half", "نمو الناتج المحلي الإجمالي في المملكة العربية السعودية في النصف الأول 2022 بلغ 11%.")
    whole = row("annual", "في عام 2023 انخفض الناتج المحلي الإجمالي في المملكة العربية السعودية بنسبة 0.9%.",
                publisher="الهيئة العامة للإحصاء")
    wrong_period = row("wrong period", "نمو الناتج المحلي الإجمالي في السعودية في الربع الرابع 2022 بلغ 5%.")
    future = row("forecast", "توقعات عام 2023: ارتفع الناتج المحلي الإجمالي في السعودية بنسبة 19%.")
    edition = row("old data", "ارتفع الناتج المحلي الإجمالي في السعودية بنسبة 16% عام 2021.", year="2023")
    reserved, coverage = select_evidence(facets, [[wrong_period, h1], [future, edition, whole]], [])
    assert [item["document_id"] for item in reserved] == ["half", "annual"]
    assert "period length" in coverage and "real versus nominal" in coverage


def test_primary_statistical_publisher_breaks_relevance_ties():
    facets = plan_research("كم بلغ عدد سكان السعودية في عام 2022؟")
    secondary = row("news", "بلغ عدد السكان في السعودية 32 مليون نسمة في 2022.", score=0.95)
    primary = row("census", "بلغ إجمالي عدد السكان في السعودية 32.2 مليون نسمة في 2022.",
                  publisher="الهيئة العامة للإحصاء", score=0.7)
    reserved, _ = select_evidence(facets, [[secondary, primary]], [])
    assert reserved[0]["document_id"] == "census"


def test_future_gdp_in_a_population_passage_does_not_verify_population():
    facets = plan_research("ما عدد سكان السعودية في 2026؟")
    old = row("older report", "الناتج المحلي في السعودية 2026 3.3%. وتتميز المملكة بارتفاع عدد السكان.",
              year="2023")
    reserved, coverage = select_evidence(facets, [[old]], [])
    assert not reserved and "no matching passage confirmed" in coverage


@pytest.mark.asyncio
async def test_pipeline_searches_each_period_and_exposes_only_cited_evidence(monkeypatch, tmp_path):
    question = "قارن معدل البطالة في السعودية في 2022 و2023؟"
    first = row("2022 bulletin", "بلغ معدل البطالة في السعودية في عام 2022 نحو 5.6%.")
    second = row("2023 bulletin", "بلغ معدل البطالة في السعودية في عام 2023 نحو 4.9%.")
    monkeypatch.setattr(rag, "hybrid_search", AsyncMock(return_value=[]))
    monkeypatch.setattr(library_store, "DEFAULT", tmp_path)
    monkeypatch.setattr(library_store, "passages", lambda *args: [])
    monkeypatch.setattr(library_store, "statistical_passages", lambda *args: [])
    calls = []

    def per_period(query, year, scope, *, subject):
        assert subject == "بطالة"
        calls.append((query, year, scope))
        return [first] if year == "2022" else [second]

    monkeypatch.setattr(library_store, "research_passages", per_period)

    async def answer(**kwargs):
        context = kwargs["context"]
        assert "2022 bulletin" in context and "2023 bulletin" in context
        return {"answer": "في 2022 بلغ المعدل 5.6% [Doc 1]. وفي 2023 بلغ 4.9% [Doc 2]."}

    monkeypatch.setattr(rag, "generate_answer", answer)
    result = await rag.rag_query(question, user_id="test-user")
    assert {year for _, year, _ in calls} == {"2022", "2023"}
    assert [source["document_id"] for source in result["sources"]] == ["2022 bulletin", "2023 bulletin"]
    assert "5.6%" in result["answer"] and "4.9%" in result["answer"]


def test_audit_rejects_reassigning_figures_to_the_wrong_period():
    evidence = [
        rag.Context("Year 2022: 5.6%.", "a", 1, 0.8),
        rag.Context("Year 2023: 4.9%.", "b", 1, 0.8),
    ]
    query = "What was the rate in 2022 and 2023?"
    assert rag._has_unsupported_numeric_claim("In 2022 it was 4.9% [Doc 1]. In 2023 it was 5.6% [Doc 2].", query, evidence)
    assert not rag._has_unsupported_numeric_claim("In 2022 it was 5.6% [Doc 1]. In 2023 it was 4.9% [Doc 2].", query, evidence)
    negative = [rag.Context("Year 2023: -0.9%.", "a", 1, 0.8)]
    assert rag._has_unsupported_numeric_claim("In 2023 it was +0.9% [Doc 1].", query, negative)
