from datetime import date
from unittest.mock import AsyncMock

import pytest

from app.core import economic_evidence, library_store, rag


def publish(title, body, number=8):
    raw = f"<<<PAGE {number}>>>\n{body}\n<<<END PAGE {number}>>>"
    assert library_store.ingest([(title + ".txt", raw.encode())])[0]["status"] == "added"
    library_store.visibility("all", True, library_store.version(), True)


@pytest.mark.asyncio
async def test_document_lookup_does_not_call_numeric_search(monkeypatch):
    publish("التقرير السنوي لبرنامج الإسكان لعام 2023م", "يشمل التقرير توثيق برامج الإسكان.")
    monkeypatch.setattr(rag, "hybrid_search", AsyncMock(side_effect=AssertionError("must use catalog")))
    result = await rag.rag_query("ابحث عن تقرير برنامج الإسكان لعام 2023.", user_id="test")
    assert "برنامج الإسكان" in result["answer"]
    assert result["sources"][0]["scope"] == "report"


@pytest.mark.asyncio
async def test_cross_document_summary_preserves_verified_part(monkeypatch):
    publish("برنامج الإسكان", "بلغت نسبة تملك الأسر السعودية 65% في عام 2024.")
    hit = dict(
        document_id="lib_fixture",
        document_name="fixture.txt",
        document_title="برنامج الإسكان",
        chunk_index=0,
        source_page=8,
        retrieval_score=0.9,
        text="بلغت نسبة تملك الأسر السعودية 65% في عام 2024.",
    )
    monkeypatch.setattr(rag.library, "passages", lambda query, scope, limit: [hit])
    monkeypatch.setattr(rag, "hybrid_search", AsyncMock(return_value=[hit]))
    monkeypatch.setattr(
        rag, "_summarize_named_document", AsyncMock(side_effect=AssertionError("not a title"))
    )
    monkeypatch.setattr(
        rag,
        "generate_answer",
        AsyncMock(
            return_value={
                "answer": "بلغت نسبة التملك 65% في عام 2024 [Doc 1].\nتضاعفت أرباح الشركات الصناعية [Doc 1].\nبلغت إشغالات الفنادق 65% [Doc 1].\nبلغ التمويل 90 مليون ريال [Doc 1]."
            }
        ),
    )
    result = await rag.rag_query("لخص أبرز إنجازات برنامج الإسكان وفقًا للتقارير المتاحة.", user_id="test")
    assert (
        "65%" in result["answer"]
        and "90" not in result["answer"]
        and "الصناعية" not in result["answer"]
        and "الفنادق" not in result["answer"]
    )
    assert result["sources"][0]["page"] == 8


def test_future_observation_is_not_an_evidence_search():
    result = economic_evidence.answer(
        "كم بلغ الناتج المحلي الإجمالي الفعلي للمملكة في عام 2040؟", "ar", today=date(2026, 1, 1)
    )
    assert "2040" in result["answer"] and "لم يبدأ" in result["answer"]
    assert result["sources"] == []
