import json
import logging
from unittest.mock import AsyncMock

import pytest

from app.core import indicators, rag, research_flow


def test_transcript_intents():
    assert not rag._is_report_catalog_request(
        "ما مدى اختلاف منهجيات احتساب حجم السوق العقاري بين التقارير المتاحة؟"
    )
    assert not rag._is_report_catalog_request(
        "ما مستهدفات رؤية 2030 التي تحققت قبل موعدها وفقًا للتقارير المتاحة؟"
    )
    assert rag._is_report_catalog_request("إيه التقارير المتاحة؟")
    assert indicators.plan("ما أحدث معدل للبطالة بين السعوديين؟ وكيف تغير مقارنة بالعام السابق؟") is None
    assert research_flow.is_study("أعد ملخصًا تنفيذيًا عن أداء الاقتصاد السعودي خلال السنوات الخمس الأخيرة")
    assert not research_flow.is_study("لخص التقرير السنوي للطيران المدني")
    assert research_flow.needs_synthesis(
        "ما مدى اختلاف منهجيات احتساب حجم السوق العقاري بين التقارير المتاحة؟"
    )
    assert research_flow.needs_synthesis(
        "احسب معدل النمو السنوي المركب لعدد سكان المملكة بين عامي 2020 و2025"
    )


@pytest.mark.asyncio
async def test_study_uses_multiple_searches_and_keeps_verified_claim(monkeypatch, tmp_path, caplog):
    question = "أعد دراسة مختصرة عن سوق الإسكان في المملكة تشمل حجم السوق والعرض والطلب والمخاطر"
    monkeypatch.setenv("RESEARCH_TRACE", "true")
    caplog.set_level(logging.INFO, logger=research_flow.__name__)
    corpus = tmp_path / "ready.sqlite"
    corpus.touch()
    monkeypatch.setattr(rag.library, "DEFAULT", corpus)
    monkeypatch.setattr(rag, "hybrid_search", AsyncMock(return_value=[]))
    monkeypatch.setattr(rag.library, "statistical_passages", lambda *_: [])
    calls = []

    def passages(query, *_):
        calls.append(query)
        return [
            dict(
                document_id="lib_home",
                document_title="تقرير الإسكان",
                chunk_index=2,
                source_page=30,
                text="بلغ العرض في سوق الإسكان 14 ألف وحدة.",
                retrieval_score=0.9,
            )
        ]

    monkeypatch.setattr(rag.library, "passages", passages)
    monkeypatch.setattr(
        rag,
        "generate_answer",
        AsyncMock(
            return_value={
                "answer": "بلغ العرض 14 ألف وحدة [Doc 1].\nبلغ الطلب 920 ألف وحدة [Doc 1].",
            }
        ),
    )
    result = await rag.rag_query(question, user_id="isolated")
    assert any(query.endswith("المخاطر") for query in calls)
    assert any(query.endswith("حجم السوق") for query in calls)
    assert "14" in result["answer"] and "920" not in result["answer"]
    assert result["sources"][0]["page"] == 30
    payload = json.loads(caplog.records[-1].message.removeprefix("research_trace "))
    assert any(event.get("intent") == "study" for event in payload["events"])
    assert any(event.get("decision") == "partial" for event in payload["events"])
