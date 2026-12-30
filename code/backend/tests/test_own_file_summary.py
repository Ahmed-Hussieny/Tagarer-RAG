"""Summaries of the caller's private uploads, and replies when nothing matches."""
from unittest.mock import AsyncMock, patch

import pytest

from app.core import rag
from app.core.retrieval import _like


def _own(title, hits, status="indexed", key="mine"):
    return {"document_id": key, "document_name": title, "document_title": title,
            "status": status, "language": "ar", "hits": hits}


async def _ask(query, own, *, titles=(), library=(), language="ar"):
    chunks = AsyncMock(return_value=[{"text": "x"}])
    result = AsyncMock(return_value={"answer": "SUMMARY"})
    with patch.object(rag, "find_own_documents", AsyncMock(return_value=own)), \
            patch.object(rag, "find_documents_by_title", AsyncMock(return_value=list(titles))), \
            patch.object(rag.library, "report_ids", lambda _title: list(library)), \
            patch.object(rag.library, "is_report", lambda _key: False), \
            patch.object(rag, "get_document_chunks", chunks), patch.object(rag, "_summary_result", result):
        reply = await rag._summarize_named_document(
            query, rag._summary_title_from_request(query), None, "user", language)
    return reply["answer"], (chunks.await_args.args[0] if chunks.await_args else None)


@pytest.mark.parametrize("query, own, title", [
    ("تقدر تلخصلي قصه سيدنا يوسف من ملفاتي؟", True, "قصه سيدنا يوسف"),
    ("لخص لي ملفي؟", True, ""),
    ("summarize the file I uploaded", True, ""),
    ("لخص تقرير التضخم", False, "التضخم"),
])
def test_request_is_read_without_question_marks_or_filler(query, own, title):
    assert bool(rag.OWN_FILES_RE.search(query)) is own
    assert rag._summary_title_from_request(query) == title


def test_spelling_variants_and_wildcards_are_handled():
    assert _like("قصه") == _like("قصة")
    assert _like("احصاء") == _like("إحصاء")
    assert _like("الطيران") == "%الطيران%"
    assert _like("50%") == "%50\\%%"


async def test_upload_is_found_by_its_contents_when_the_filename_differs():
    assert await _ask("لخصلي قصه سيدنا يوسف من ملفاتي؟", [_own("doc1.pdf", 3)]) == ("SUMMARY", "mine")


async def test_only_ready_upload_is_used_when_no_name_is_given():
    assert await _ask("لخص لي ملفي", [_own("doc1.pdf", 0)]) == ("SUMMARY", "mine")


async def test_unfinished_upload_is_reported_not_called_missing():
    answer, used = await _ask("لخص قصة يوسف من ملفاتي", [_own("yusuf.pdf", 0, "processing")])
    assert "قيد المعالجة" in answer and "yusuf.pdf" in answer and used is None


async def test_my_files_never_falls_back_to_the_shared_library():
    shared = {"document_id": "shared", "document_title": "تقرير التضخم", "document_name": "x"}
    answer, used = await _ask("لخص تقرير التضخم من ملفاتي", [], titles=[shared], library=[shared])
    assert used is None and "لا توجد ملفات مرفوعة" in answer


async def test_off_topic_request_explains_what_the_assistant_does():
    answer, used = await _ask("تعرف تلخصلي قصه سيدنا يوسف؟", [_own("budget.pdf", 1)])
    assert used is None and "متخصص في التقارير" in answer
