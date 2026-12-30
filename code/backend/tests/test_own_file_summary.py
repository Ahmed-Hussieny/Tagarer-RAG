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


def _upload(key, name="story.pdf", title="قصة يوسف", when="2026-12-30"):
    return {**_own(title, 3, key=key), "document_name": name, "uploaded": when, "uploaded_at": f"{when}T{key}"}


async def _chat(turns, own, texts):
    """Run a whole conversation through rag_query, feeding each reply back as history."""
    history, used = [], []

    async def chunks(key, user_id):
        used.append(key)
        return [{"text": texts[key]}]

    async def summary(_query, _chunks, document, *_rest):
        return {"answer": f"SUMMARY {document['document_id']}", "sources": [document]}

    with patch.object(rag, "find_own_documents", AsyncMock(return_value=own)), \
            patch.object(rag, "find_documents_by_title", AsyncMock(return_value=[dict(item) for item in own])), \
            patch.object(rag.library, "report_ids", lambda _title: []), \
            patch.object(rag.library, "is_report", lambda _key: False), \
            patch.object(rag, "get_document_chunks", chunks), patch.object(rag, "_summary_result", summary):
        for turn in turns:
            answer = (await rag.rag_query(turn, user_id="user", history=list(history)))["answer"]
            history += [{"role": "user", "content": turn}, {"role": "assistant", "content": answer}]
    return [message["content"] for message in history if message["role"] == "assistant"]


async def test_identical_uploads_are_summarized_without_asking():
    answers = await _chat(["لخصلي قصه سيدنا يوسف من ملفاتي؟"], [_upload("a"), _upload("b")],
                          {"a": "نفس  النص", "b": "نفس النص"})
    assert answers == ["SUMMARY b"]


@pytest.mark.parametrize("reply, expected", [
    ("اول واحده", "b"), ("الأولى", "b"), ("1", "b"), ("١", "b"), ("لخص الأول", "b"),
    ("التاني", "a"), ("تاني واحد", "a"),
    ("رقم ٢", "a"), ("الثانية", "a"), ("الأخير", "a"), ("the second one", "a"), ("old.pdf", "a"),
])
async def test_reply_to_the_numbered_list_selects_that_file(reply, expected):
    own = [_upload("a", "old.pdf"), _upload("b", "new.pdf")]
    first, second = await _chat(["لخصلي قصه سيدنا يوسف من ملفاتي؟", reply], own, {"a": "نص", "b": "نص آخر"})
    assert "1. قصة يوسف (new.pdf" in first and "2. قصة يوسف (old.pdf" in first
    assert second == f"SUMMARY {expected}"


async def test_choosing_from_the_list_of_all_my_files():
    own = [_upload("a", title="الميزانية"), _upload("b", title="العقود")]
    first, second = await _chat(["لخص لي ملفي", "2"], own, {"a": "نص", "b": "نص آخر"})
    assert "2. العقود" in first and second == "SUMMARY b"


def test_a_new_question_or_unknown_number_is_not_a_selection():
    history = [{"role": "user", "content": "لخص قصة يوسف"},
               {"role": "assistant", "content": f"وجدت:\n1. أ\n2. ب\n{rag._CHOICE_PROMPT['ar']}"}]
    assert rag._summary_choice("كم عدد السكان في 2022؟", history) is None
    assert rag._summary_choice("5", history) is None
    assert rag._summary_choice("1", [{"role": "assistant", "content": "1. عنوان"}]) is None
