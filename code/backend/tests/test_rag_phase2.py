"""Tests for Phase 2 RAG enhancements: confidence scoring, summarization, HyDE."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from app.core.rag import compute_confidence, hyde_generate, summarize_document


class TestComputeConfidence:
    def test_empty_returns_none(self):
        assert compute_confidence([]) is None

    def test_high_scores_high_confidence(self):
        contexts = [{"score": 0.9}, {"score": 0.85}, {"score": 0.8}]
        conf = compute_confidence(contexts)
        assert conf is not None
        assert 0.5 <= conf <= 1.0

    def test_low_scores_low_confidence(self):
        contexts = [{"score": 0.1}, {"score": 0.2}, {"score": 0.15}]
        conf = compute_confidence(contexts)
        assert conf is not None
        assert conf < 0.3

    def test_few_contexts_penalized(self):
        single = compute_confidence([{"score": 1.0}])
        three = compute_confidence([{"score": 1.0}] * 3)
        assert single is not None and three is not None
        assert single < three  # coverage factor penalizes 1 chunk

    def test_score_clamped_to_unit(self):
        conf = compute_confidence([{"score": 5.0}] * 3)
        assert conf is not None and conf <= 1.0

    def test_missing_score_treated_as_zero(self):
        assert compute_confidence([{}, {}, {}]) == 0.0

    def test_mixed_scores(self):
        conf = compute_confidence([{"score": 0.9}, {"score": 0.1}, {"score": 0.5}])
        assert conf is not None
        assert 0.0 <= conf <= 1.0


class TestSummarizeDocument:
    @patch("app.core.rag.create_llm")
    async def test_returns_summary(self, mock_create):
        fake_llm = MagicMock()
        fake_llm.chat.return_value = {"content": "A concise summary of the doc."}
        mock_create.return_value = fake_llm
        result = await summarize_document("Some long text " * 100)
        assert result == "A concise summary of the doc."
        mock_create.assert_called_once()

    @patch("app.core.rag.create_llm")
    async def test_empty_content_on_failure(self, mock_create):
        fake_llm = MagicMock()
        fake_llm.chat.side_effect = RuntimeError("llm down")
        mock_create.return_value = fake_llm
        assert await summarize_document("text") == ""

    @patch("app.core.rag.create_llm")
    async def test_truncates_very_long_input(self, mock_create):
        fake_llm = MagicMock()
        fake_llm.chat.return_value = {"content": "summary"}
        mock_create.return_value = fake_llm
        result = await summarize_document("x" * 100_000, max_chars=6000)
        assert result == "summary"
        # The snippet passed to the prompt must be capped at max_chars
        prompt_arg = fake_llm.chat.call_args[0][0][1]["content"]
        assert prompt_arg.count("x") == 6000


class TestHydeGenerate:
    @patch("app.core.rag.create_llm")
    async def test_returns_hypothetical_doc(self, mock_create):
        fake_llm = MagicMock()
        fake_llm.chat.return_value = {"content": "A hypothetical document about AI."}
        mock_create.return_value = fake_llm
        result = await hyde_generate("what is AI")
        assert "hypothetical" in result.lower()

    @patch("app.core.rag.create_llm")
    async def test_empty_on_failure(self, mock_create):
        fake_llm = MagicMock()
        fake_llm.chat.side_effect = RuntimeError("llm down")
        mock_create.return_value = fake_llm
        assert await hyde_generate("query") == ""
