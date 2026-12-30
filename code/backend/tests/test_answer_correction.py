"""One corrective model call when the draft fails the figure checks."""
from unittest.mock import AsyncMock, patch

import pytest

from app.core import rag
from app.core.llm import LLMBusyError

PAGE = {"document_id": "own", "chunk_index": 0, "document_title": "تقرير السكان 2022", "retrieval_score": 0.9,
        "text": "في عام 2022 مكة المكرمة (8.0 مليون نسمة)، المنطقة الشرقية (5.1 مليون نسمة)."}
QUESTION = "كم سكان مكة والشرقية وعسير؟"
DRAFT = "• مكة 8.0 مليون [Doc 1].\n• الشرقية 5.1 مليون [Doc 1].\n• عسير 1.8 مليون [Doc 1]."
FIXED = "• مكة 8.0 مليون [Doc 1].\n• الشرقية 5.1 مليون [Doc 1].\nعدد سكان عسير غير متوفر في المصدر."


def _reply(text, tokens=10):
    return {"answer": text, "model": "m", "usage": {"total_tokens": tokens}}


async def _run(*replies, question=QUESTION, page=PAGE):
    generate = AsyncMock(side_effect=list(replies))
    with patch.object(rag, "hybrid_search", AsyncMock(return_value=[page])), patch.object(rag, "generate_answer", generate):
        return await rag.rag_query(question), generate


async def test_better_correction_replaces_the_draft_and_its_tokens_are_counted():
    result, generate = await _run(_reply(DRAFT), _reply(FIXED, 7))
    assert generate.await_count == 2 and result["usage"]["total_tokens"] == 17
    assert "غير متوفر" in result["answer"] and "1.8" not in result["answer"] and "بقية التفاصيل" not in result["answer"]
    request = generate.await_args.kwargs["query"]
    assert "عسير 1.8 مليون" in request and "not in the passage" in request


async def test_clean_answer_costs_one_call():
    result, generate = await _run(_reply(FIXED))
    assert generate.await_count == 1 and "8.0" in result["answer"]


@pytest.mark.parametrize("second", [
    _reply(DRAFT), _reply("• مكة 9.9 مليون [Doc 1]."), _reply("لا توجد معلومات."), _reply(""), LLMBusyError("busy"),
])
async def test_draft_is_kept_when_the_correction_is_not_better(second):
    result, generate = await _run(_reply(DRAFT), second)
    assert generate.await_count == 2
    assert "8.0" in result["answer"] and "5.1" in result["answer"]
    assert "1.8" not in result["answer"] and "9.9" not in result["answer"]


async def test_scope_warning_triggers_the_correction():
    page = {**PAGE, "text": "سجل إنفاق الزوار القادمين من الخارج في عام 2024م نحو 153.6 مليار ريال."}
    result, generate = await _run(
        _reply("إجمالي الإنفاق السياحي 153.6 مليار في 2024 [Doc 1]."),
        _reply("بلغ إنفاق القادمين من الخارج 153.6 مليار في 2024، والإجمالي غير متوفر [Doc 1]."),
        question="كم إجمالي الإنفاق السياحي 2024؟", page=page)
    assert generate.await_count == 2 and "تنبيه" not in result["answer"] and "القادمين من الخارج" in result["answer"]


async def test_correction_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("ANSWER_REPAIR", "0")
    result, generate = await _run(_reply(DRAFT))
    assert generate.await_count == 1 and "بقية التفاصيل" in result["answer"]
