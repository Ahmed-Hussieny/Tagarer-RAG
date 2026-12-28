from unittest.mock import AsyncMock, Mock

import pytest

from app.api.chat import ChatIn, choose_chat_top_k
from app.core import rag
from app.core.rag import (
    _contextual_search_query,
    _is_acknowledgment,
    _is_report_catalog_continuation,
    _is_report_catalog_request,
)


def test_default_chat_retrieves_more_than_five_chunks():
    assert choose_chat_top_k("ما أبرز النقاط؟") == 8


def test_detailed_requests_retrieve_more_evidence():
    assert choose_chat_top_k("اشرح التقرير بالتفصيل") == 14
    assert choose_chat_top_k("compare the two approaches") == 14


def test_explicit_top_k_is_preserved():
    payload = ChatIn(message="اشرح بالتفصيل", top_k=6)
    assert choose_chat_top_k(payload.message, payload.top_k) == 6


def test_short_followup_includes_the_previous_topic_in_retrieval():
    history = [
        {"role": "user", "content": "لخص التقرير السنوي للطيران المدني لعام 2013"},
        {"role": "assistant", "content": "يتناول التقرير نشاط المطارات وحركة المسافرين."},
    ]
    query = _contextual_search_query("اشرح أكتر", history)
    assert "التقرير السنوي للطيران المدني لعام 2013" in query
    assert "اشرح أكتر" in query


def test_standalone_question_does_not_inherit_previous_topic():
    history = [{"role": "user", "content": "التقرير السنوي"}]
    assert _contextual_search_query("ما عدد المطارات؟", history) == "ما عدد المطارات؟"


def test_catalog_request_and_continuation_are_explicit_intents():
    assert _is_report_catalog_request("ايه التقارير المتاحة؟")
    assert _is_report_catalog_request("ايه التقارير المتاحه؟")
    assert _is_report_catalog_request("ايه كل التقارير المتاحه؟")
    assert _is_report_catalog_request("ايه التقارير اللي ممكن تجاوبني عليها؟")
    assert _is_report_catalog_request("list all reports")
    assert _is_report_catalog_continuation("المزيد")
    assert _is_report_catalog_continuation("كمل")
    assert not _is_report_catalog_continuation("لخص التقرير السنوي")


def test_acknowledgments_are_not_treated_as_document_search_queries():
    assert _is_acknowledgment("اه")
    assert _is_acknowledgment("تمام.")
    assert _is_acknowledgment("yeah")
    assert not _is_acknowledgment("اه، لخص التقرير")


async def test_acknowledgment_gets_a_direct_reply_without_search(monkeypatch):
    async def fail_search(**_kwargs):
        raise AssertionError("A bare acknowledgment must not trigger retrieval")

    monkeypatch.setattr(rag, "hybrid_search", fail_search)
    result = await rag.rag_query("اه", user_id="user-1")
    assert result["sources"] == []
    assert result["needs_human"] is False
    assert "اسألني عن التقرير" in result["answer"]


@pytest.mark.parametrize(("message", "expected"), [
    ("عامل إيه؟", "أنا بخير"),
    ("إزّيك؟", "أنا بخير"),
    ("Hi 👋", "مرحبًا"),
    ("السلام عليكم، كيف حالك؟", "أنا بخير"),
    ("صباح الخير!", "صباح النور"),
    ("Thank you!", "على الرحب والسعة"),
])
@pytest.mark.parametrize("report_id", [None, "selected-report"])
async def test_social_turn_skips_retrieval_and_model(monkeypatch, message, expected, report_id):
    search = AsyncMock(side_effect=AssertionError("Unexpected search"))
    model = Mock(side_effect=AssertionError("Unexpected model call"))
    monkeypatch.setattr(rag, "hybrid_search", search)
    monkeypatch.setattr(rag.library, "passages", search)
    monkeypatch.setattr(rag, "create_llm", model)
    result = await rag.rag_query(
        message, use_hybrid=True, report_id=report_id,
        history=[{"role": "user", "content": "ما عدد المطارات في التقرير؟"}],
    )
    assert result["answer"].startswith(expected)
    assert result["sources"] == result["all_contexts"] == []
    assert result["needs_human"] is False
    assert result["model"] is None


@pytest.mark.parametrize("message", ["Hi, what is the number of airports?", "أهلًا، كم عدد المطارات؟"])
async def test_greeting_with_a_question_still_searches(monkeypatch, message):
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(rag, "hybrid_search", search)
    monkeypatch.setattr(rag, "generate_answer", AsyncMock(return_value={"answer": "الإجابة"}))
    await rag.rag_query(message, use_hybrid=True)
    search.assert_awaited_once()
    assert search.await_args.kwargs["query"] == message


async def test_report_catalog_uses_authoritative_paged_list_without_semantic_search(monkeypatch):
    rows = [
        {
            "document_id": str(index),
            "document_title": f"تقرير {index}",
            "document_name": "source.txt",
            "language": "ar",
        }
        for index in range(1, 26)
    ]
    calls = []

    async def list_reports(offset, limit):
        calls.append((offset, limit))
        return rows, 30

    async def fail_search(**_kwargs):
        raise AssertionError("Catalog requests must not use semantic retrieval")

    monkeypatch.setattr(rag, "list_shared_reports", list_reports)
    monkeypatch.setattr(rag, "hybrid_search", fail_search)
    result = await rag.rag_query("ايه كل التقارير المتاحة؟", user_id="user-1")
    assert calls == [(0, 25)]
    assert "عرض 1–25 من 30" in result["answer"]
    assert "تقرير 25" in result["answer"]
    assert result["_catalog_next_offset"] == 25
    assert result["needs_human"] is False


async def test_report_catalog_continuation_uses_saved_offset(monkeypatch):
    calls = []

    async def list_reports(offset, limit):
        calls.append((offset, limit))
        return [
            {
                "document_id": str(index),
                "document_title": f"تقرير {index}",
                "document_name": "source.txt",
                "language": "ar",
            }
            for index in range(26, 31)
        ], 30

    monkeypatch.setattr(rag, "list_shared_reports", list_reports)
    result = await rag.rag_query("المزيد", user_id="user-1", catalog_offset=25)
    assert calls == [(25, 25)]
    assert "عرض 26–30 من 30" in result["answer"]
    assert result["_catalog_next_offset"] == 30
