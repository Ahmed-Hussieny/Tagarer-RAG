"""Tests for the RAG pipeline: context assembly, prompt building, citations, snippets."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.rag import (
    CITATION_PATTERN,
    SYSTEM_PROMPT,
    Context,
    assemble_context,
    build_rag_prompt,
    extract_citations,
    generate_snippet,
    rag_query,
    _summarize_chunk_batches,
    _summary_title_from_request,
    _title_match_score,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_results() -> list[dict[str, Any]]:
    return [
        {
            "text": "The company revenue grew by 15% in Q3 2024, driven by strong sales in the Middle East region.",
            "document_id": "doc-001",
            "chunk_index": 0,
            "score": 0.92,
            "language": "en",
        },
        {
            "text": "Operating expenses decreased by 8% compared to the previous year due to cost optimization initiatives.",
            "document_id": "doc-001",
            "chunk_index": 1,
            "score": 0.85,
            "language": "en",
        },
        {
            "text": "The board approved a $500M share buyback program to be executed over the next 12 months.",
            "document_id": "doc-002",
            "chunk_index": 0,
            "score": 0.78,
            "language": "en",
        },
    ]


# ---------------------------------------------------------------------------
# Task 12: assemble_context
# ---------------------------------------------------------------------------


class TestAssembleContext:
    def test_empty_results(self):
        context, ctxs = assemble_context([])
        assert context == ""
        assert ctxs == []

    def test_basic_context(self, mock_results):
        context, ctxs = assemble_context(mock_results)
        assert "[Doc 1, Chunk 0]" in context
        assert "[Doc 2, Chunk 1]" in context
        assert "revenue grew" in context
        assert len(ctxs) == 3

    def test_context_metadata(self, mock_results):
        context, ctxs = assemble_context(mock_results)
        assert ctxs[0].document_id == "doc-001"
        assert ctxs[0].chunk_index == 0
        assert ctxs[0].score == 0.92
        assert ctxs[1].document_id == "doc-001"
        assert ctxs[1].chunk_index == 1

    def test_context_max_tokens(self, mock_results):
        context, ctxs = assemble_context(mock_results, max_tokens=50)
        assert len(context) < 500
        assert len(ctxs) <= 3

    def test_context_no_text_results(self):
        results = [{"document_id": "x", "chunk_index": 0, "score": 0.5, "text": ""}]
        context, ctxs = assemble_context(results)
        assert context == ""
        assert ctxs == []


# ---------------------------------------------------------------------------
# Task 12, 13: build_rag_prompt
# ---------------------------------------------------------------------------


class TestBuildRagPrompt:
    def test_basic_prompt_structure(self, mock_results):
        context, ctxs = assemble_context(mock_results)
        messages = build_rag_prompt("What is the revenue growth?", context)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[0]["content"] == SYSTEM_PROMPT
        assert messages[1]["role"] == "user"
        assert "What is the revenue growth?" in messages[1]["content"]
        assert "[Doc 1" in messages[1]["content"]

    def test_prompt_with_history(self, mock_results):
        context, ctxs = assemble_context(mock_results[:1])
        history = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
        ]
        messages = build_rag_prompt("Follow-up question", context, history=history)
        assert len(messages) == 4
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[1]["content"] == "Previous question"
        assert messages[2]["role"] == "assistant"
        assert messages[2]["content"] == "Previous answer"
        assert messages[3]["role"] == "user"

    def test_prompt_empty_context(self):
        messages = build_rag_prompt("Test query", "")
        assert len(messages) == 2
        assert "No relevant context" in messages[1]["content"]


# ---------------------------------------------------------------------------
# Task 15: generate_snippet
# ---------------------------------------------------------------------------


class TestGenerateSnippet:
    def test_basic_snippet(self):
        text = "The company revenue grew by 15% in Q3 2024. This was driven by strong sales in the Middle East region. Operating costs remained stable."
        snippet = generate_snippet(text, "revenue growth Q3")
        assert "revenue" in snippet
        assert len(snippet) <= 200

    def test_short_text(self):
        text = "Short text."
        snippet = generate_snippet(text, "query")
        assert snippet == "Short text."

    def test_empty_text(self):
        assert generate_snippet("", "query") == ""

    def test_snippet_with_ellipsis(self):
        text = (
            "This is a very long text that should definitely be truncated because it exceeds "
            "the maximum allowed character count for snippet preview. " * 20
        )
        snippet = generate_snippet(text, "long text", max_chars=100)
        assert len(snippet) <= 100

    def test_snippet_query_match(self):
        text = "First sentence about unrelated topic. Second sentence discusses profit margins and growth. Third sentence is also irrelevant."
        snippet = generate_snippet(text, "profit margins growth")
        assert "profit margins" in snippet

    def test_ocr_dividers_are_not_snippets(self):
        assert generate_snippet("----\n_ _ _\n•\n━ ━", "تقرير") == ""

    def test_ocr_separators_do_not_hide_readable_text(self):
        text = "----\n" * 100 + "ارتفع عدد السكان إلى ٣٤٫١ مليون.\n-\n"
        assert generate_snippet(text, "عدد السكان") == "ارتفع عدد السكان إلى ٣٤٫١ مليون."

    def test_long_opening_does_not_hide_relevant_sentence(self):
        text = "مقدمة عامة " * 80 + ".\nبلغ عدد السكان ٣٤٫١ مليون."
        assert "بلغ عدد السكان ٣٤٫١ مليون." in generate_snippet(text, "عدد السكان")

    def test_strips_ocr_page_tags_but_keeps_prose_references(self):
        text = "<<<END PAGE 62>>>\n<<<PAGE 63/99>>>\nراجع الصفحة ٦٣ من التقرير.\n--- صفحة ٦٤ ---"
        assert generate_snippet(text, "راجع") == "راجع الصفحة ٦٣ من التقرير."
        assert generate_snippet("<<<PAGE 2/3>>>\n--- صفحة ٢ ---", "تقرير") == ""

    def test_strips_escaped_page_tags_inline(self):
        from app.core.rag import format_answer_for_display

        assert format_answer_for_display(r"النتيجة \<\<\<END PAGE 62>>> ٤٠٪") == "النتيجة ٤٠٪"
        assert format_answer_for_display("&lt;&lt;&lt;PAGE 3/9&gt;&gt;&gt;\nنتيجة التقرير") == "نتيجة التقرير"

    def test_none_text(self):
        assert generate_snippet(None, "query") == ""


# ---------------------------------------------------------------------------
# Task 14: extract_citations
# ---------------------------------------------------------------------------


class TestExtractCitations:
    def test_grouped_citations_only_reference_valid_passages(self):
        from app.core.rag import format_answer_for_display

        results = [{"text": ""}, {"text": "Saudi Arabia registered 11% growth in H1 2022.",
                                  "document_id": "gcc", "chunk_index": 42}]
        prompt, contexts = assemble_context(results)
        assert "[Doc 1, Chunk 42]" in prompt
        answer = "The period was H1 2022 [Doc 1, doc 5]."
        assert [citation.document_id for citation in extract_citations(answer, contexts)] == ["gcc"]
        assert format_answer_for_display(answer) == "The period was H1 2022."
        assert not extract_citations("Wrong passage [Doc 1, Chunk 90]", contexts)

    def test_extract_basic_citations(self):
        answer = "The revenue grew by 15% in Q3 [Doc 1]. Operating expenses decreased [Doc 2]."
        sources = [
            Context(text="revenue data", document_id="doc-001", chunk_index=0, score=0.9),
            Context(text="expense data", document_id="doc-002", chunk_index=1, score=0.8),
        ]
        citations = extract_citations(answer, sources)
        assert len(citations) == 2
        assert citations[0].document_id == "doc-001"
        assert citations[1].document_id == "doc-002"

    def test_extract_no_citations(self):
        answer = "The revenue grew without any citations."
        sources = [Context(text="data", document_id="doc-001", chunk_index=0, score=0.9)]
        citations = extract_citations(answer, sources)
        assert citations == []

    def test_extract_out_of_range(self):
        answer = "Some claim [Doc 99] is referenced."
        sources = [Context(text="data", document_id="doc-001", chunk_index=0, score=0.9)]
        citations = extract_citations(answer, sources)
        assert citations == []

    def test_extract_duplicates(self):
        answer = "First mention [Doc 1]. Second mention [Doc 1]."
        sources = [Context(text="data", document_id="doc-001", chunk_index=0, score=0.9)]
        citations = extract_citations(answer, sources)
        assert len(citations) == 1  # deduplicated

    def test_empty_answer(self):
        assert extract_citations("", []) == []

    def test_citation_pattern(self):
        assert CITATION_PATTERN.findall("[Doc 1]") == [("1", "")]
        assert CITATION_PATTERN.findall("[Doc 2, Chunk 5]") == [("2", "5")]
        assert CITATION_PATTERN.findall("No citation here") == []


# ---------------------------------------------------------------------------
# Task 12: rag_query integration (mocked)
# ---------------------------------------------------------------------------


class TestRagQuery:
    def test_summary_request_extracts_report_title(self):
        title = _summary_title_from_request("لخصلي التقرير السنوي للهيئة العامة للطيران المدني لعام 2013م")
        assert "للطيران" in title
        assert "2013م" in title

    def test_summary_followup_uses_previous_user_turn(self):
        title = _summary_title_from_request(
            "لخصه باختصار",
            history=[{"role": "user", "content": "التقرير السنوي للهيئة العامة للطيران المدني لعام 2013م"}],
        )
        assert "2013م" in title

    def test_summary_followup_ignores_unrelated_previous_turns(self):
        title = _summary_title_from_request(
            "لخصه باختصار",
            history=[{"role": "user", "content": "محتاج مساعدة في حسابي"}],
        )
        assert title == ""

    def test_document_title_match_ignores_generic_words(self):
        assert _title_match_score(
            "للهيئة العامة للطيران المدني 2013م",
            "التقرير السنوي للهيئة العامة للطيران المدني لعام 2013م",
        ) > 0.8

    async def test_named_document_summary_uses_all_chunks_not_top_k(self, monkeypatch):
        chunks = [
            {
                "document_id": "aviation-2013",
                "document_name": "aviation.txt",
                "document_title": "التقرير السنوي للهيئة العامة للطيران المدني لعام 2013م",
                "chunk_index": index,
                "text": f"محتوى التقرير، المقطع {index}",
                "language": "ar",
                "token_count": 5,
                "score": 1.0,
            }
            for index in range(30)
        ]
        monkeypatch.setattr("app.core.rag.find_documents_by_title", AsyncMock(return_value=[{
            "document_id": "aviation-2013",
            "document_name": "التقرير السنوي للهيئة العامة للطيران المدني لعام 2013م.txt",
            # The first OCR line can be content rather than a document title.
            "document_title": "مقدمة عن خدمات الطيران",
        }]))
        monkeypatch.setattr("app.core.rag.get_document_chunks", AsyncMock(return_value=chunks))
        summarize = AsyncMock(return_value="ملخص شامل للتقرير.")
        monkeypatch.setattr("app.core.rag._summarize_chunk_batches", summarize)
        monkeypatch.setattr("app.core.llm.route_model", lambda query, explicit=None: "test-model")
        monkeypatch.setattr("app.core.rag.hybrid_search", AsyncMock(side_effect=AssertionError("must not use top-k search")))

        result = await rag_query("لخصلي التقرير السنوي للهيئة العامة للطيران المدني لعام 2013م", user_id="user-1")

        assert result["answer"] == "ملخص شامل للتقرير."
        summarize.assert_awaited_once_with(chunks, model="test-model", language="ar")
        assert len(result["all_contexts"]) == 5
        assert {item["chunk_index"] for item in result["all_contexts"]} == {0, 7, 14, 22, 29}

    async def test_capability_question_does_not_search_random_documents(self, monkeypatch):
        monkeypatch.setattr("app.core.llm.route_model", lambda query, explicit=None: "test-model")
        monkeypatch.setattr("app.core.rag.hybrid_search", AsyncMock(side_effect=AssertionError("must not search")))

        result = await rag_query("تعرف تساعدني في ايه؟")

        assert "ألخّص تقريرًا كاملًا" in result["answer"]
        assert result["sources"] == []

    async def test_map_reduce_summary_includes_all_chunks(self, monkeypatch):
        llm = MagicMock()
        llm.chat.return_value = {"content": "summary"}
        monkeypatch.setattr("app.core.rag.create_llm", lambda **kwargs: llm)
        chunks = [{"chunk_index": i, "text": f"source-{i}", "token_count": 15001} for i in range(6)]

        result = await _summarize_chunk_batches(chunks, model="test-model", language="en")

        assert result == "summary"
        assert llm.chat.call_count == 8  # six map calls, one reduction, one final summary
        mapped_texts = [call.args[0][1]["content"] for call in llm.chat.call_args_list[:6]]
        assert all(f"source-{index}" in content for index, content in enumerate(mapped_texts))
        assert all("Write the summary in English." in call.args[0][1]["content"] for call in llm.chat.call_args_list)

    async def test_empty_query(self):
        result = await rag_query("")
        assert result["answer"] == "Please provide a query."
        assert result["sources"] == []

    async def test_rag_query_error_propagates(self, monkeypatch):
        """Search failures propagate so the API layer can map them (nothing is charged)."""

        async def mock_search(*args, **kwargs):
            raise Exception("search backend not available")

        monkeypatch.setattr("app.core.rag.hybrid_search", mock_search)

        with pytest.raises(Exception, match="search backend not available"):
            await rag_query("test query", use_hybrid=True)

    async def test_rag_query_with_mocked_search(self, monkeypatch):
        """Test full rag_query with mocked search returning data."""

        async def mock_search(*args, **kwargs):
            return [
                {
                    "text": "Paris is the capital of France with a population of 2.1 million.",
                    "document_id": "doc-france",
                    "chunk_index": 0,
                    "score": 0.95,
                    "language": "en",
                },
                {
                    "text": "France is located in Western Europe and borders several countries.",
                    "document_id": "doc-france",
                    "chunk_index": 1,
                    "score": 0.82,
                    "language": "en",
                },
            ]

        monkeypatch.setattr("app.core.rag.hybrid_search", mock_search)

        # Mock the LLM call within generate_answer via create_llm factory
        def mock_create_llm(**kwargs):
            mock_llm = MagicMock()
            mock_llm.chat.return_value = {
                "content": "Paris is the capital of France [Doc 1].",
                "model": "test-model",
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            }
            return mock_llm

        monkeypatch.setattr("app.core.rag.create_llm", mock_create_llm)

        result = await rag_query("What is the capital of France?", use_hybrid=True)
        assert result["answer"] == "Paris is the capital of France."
        assert result["language"] == "en"
        assert len(result["all_contexts"]) == 2
        assert result["all_contexts"][0]["document_id"] == "doc-france"
        assert result["all_contexts"][1]["chunk_index"] == 1
