from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core import rag, retrieval


@pytest.mark.asyncio
async def test_indicator_miss_can_recover_natively(monkeypatch, tmp_path):
    database = tmp_path / "reports.sqlite"
    database.touch()
    monkeypatch.setattr(rag.library, "DEFAULT", database)
    monkeypatch.setattr(rag.demographic_evidence, "answer", lambda *a: None)
    monkeypatch.setattr(rag.economic_evidence, "answer", lambda *a: None)
    monkeypatch.setattr(rag.indicators, "plan", lambda *a: object())
    monkeypatch.setattr(rag.indicators, "investigate", AsyncMock(return_value={"answer": "missing", "sources": []}))
    monkeypatch.setattr(rag.library, "passages", lambda *a: [])
    monkeypatch.setattr(rag.library, "statistical_passages", lambda *a: [])
    monkeypatch.setattr(rag, "plan_research", lambda *a: [])
    monkeypatch.setattr(rag.library, "recovery_passages", lambda *a: [])
    native = AsyncMock(side_effect=[[], [{
        "text": "في 2023 سجلت صادرات السلع 30 مليون ريال.",
        "document_id": "trade",
        "document_title": "إحصاءات التجارة",
        "source_page": 9,
        "chunk_index": 2,
        "retrieval_score": 0.85,
    }]])
    monkeypatch.setattr(rag, "hybrid_search", native)
    generator = AsyncMock(return_value={"answer": "سجلت صادرات السلع 30 مليون ريال في 2023 [Doc 1]."})
    monkeypatch.setattr(rag, "generate_answer", generator)

    result = await rag.rag_query("كم بلغت صادرات السلع عام 2023؟", user_id="tester")
    assert result["sources"][0]["page"] == 9
    assert native.await_count == 2
    assert native.await_args.kwargs["user_id"] == "tester"
    assert generator.await_count == 1


@pytest.mark.asyncio
async def test_hybrid_uses_fts_when_embedding_is_unavailable(monkeypatch):
    def offline(query):
        raise RuntimeError("provider is unavailable")

    fts = AsyncMock(return_value=[{"score": 0.5}])
    monkeypatch.setattr(retrieval, "generate_embedding", offline)
    monkeypatch.setattr(retrieval, "_fts_leg", fts)
    assert await retrieval.hybrid_search("tourism", user_id="isolated") == [
        {"score": 0.5, "retrieval_score": 1.0}
    ]
    fts.assert_awaited_once_with("tourism", 10, None, "isolated", strict=True)


def test_native_page_attribution_requires_complete_unambiguous_page():
    row = SimpleNamespace(document_id="d", chunk_index=8, score=0.8, language="en", token_count=8)
    single = "<<<PAGE 4/10>>>\nRecorded inflation\n<<<END PAGE 4>>>"
    row.text = single
    assert retrieval._result_row_to_dict(row)["source_page"] == 4
    row.text = single + "\n<<<PAGE 5/10>>>\nRetail prices"
    assert "source_page" not in retrieval._result_row_to_dict(row)


def test_percentage_claim_requires_a_percentage_in_the_cited_passage():
    context = rag.Context("Public spending was 42 billion SAR in 2023.", "d", 1, 0.8)
    assert rag._has_unsupported_numeric_claim("Spending was 42% in 2023 [Doc 1].", "", [context])
    matched = rag.Context("بلغت النسبة ٤٢ في المئة في 2023.", "d", 1, 0.8)
    assert not rag._has_unsupported_numeric_claim("بلغت النسبة ٤٢٪ في 2023 [Doc 1].", "", [matched])


@pytest.mark.asyncio
async def test_hybrid_lexical_retry_only_when_the_raw_query_misses(monkeypatch):
    fts = AsyncMock(side_effect=[[], [{"score": 0.4}]])
    monkeypatch.setattr(retrieval, "_fts_leg", fts)
    result = await retrieval._hybrid_fts("كم بلغ التضخم في السعودية عام 2024؟", 12, "ar", "reader")
    assert result == [{"score": 0.4}]
    assert "التضخم" in fts.await_args.args[0] and " OR " in fts.await_args.args[0]
    assert fts.await_args.args[1:] == (12, "ar", "reader")


@pytest.mark.asyncio
async def test_discovery_uses_local_title_with_arabic_year_suffix_when_native_unavailable(monkeypatch):
    unavailable = AsyncMock(side_effect=RuntimeError("catalog offline"))
    monkeypatch.setattr(rag, "find_documents_by_title", unavailable)
    monkeypatch.setattr(rag.library, "report_ids", lambda q: [{
        "document_id": "lib_housing", "document_name": "housing.txt",
        "document_title": "التقرير السنوي لبرنامج الاسكان لعام 2023م",
    }])
    result = await rag.rag_query("ابحث عن تقرير برنامج الإسكان لعام 2023.", user_id="reader")
    assert result["sources"][0]["document_id"] == "lib_housing"
    assert result["sources"][0]["page"] is None


def test_decompose_explicit_education_dimensions_independent_of_sector():
    plan = rag.research_flow.research_queries(
        "Prepare a report on Saudi education covering enrollment, teaching staff, and school capacity"
    )
    assert len(plan) == 3
    assert all("saudi education" in query for query in plan)
    assert plan[2].endswith("school capacity")
