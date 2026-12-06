"""Tests for the Postgres full-text search leg (hybrid lexical recall)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.retrieval import _fts_leg


def _row(text: str, doc_id: str, idx: int, score: float):
    row = MagicMock()
    row.text = text
    row.document_id = doc_id
    row.chunk_index = idx
    row.score = score
    row.language = "en"
    row.token_count = 5
    return row


class TestFtsLeg:
    @patch("app.core.retrieval.async_session")
    async def test_returns_mapped_results(self, mock_session_factory):
        row = _row("full text match", "doc-1", 0, 0.88)
        session = AsyncMock()
        session.execute.return_value = MagicMock(all=MagicMock(return_value=[row]))
        mock_session_factory.return_value.__aenter__.return_value = session

        results = await _fts_leg("query", top_k=5, lang_filter=None)
        assert len(results) == 1
        assert results[0]["text"] == "full text match"
        assert results[0]["document_id"] == "doc-1"
        assert results[0]["score"] == pytest.approx(0.88)

    @patch("app.core.retrieval.async_session")
    async def test_db_error_returns_empty(self, mock_session_factory):
        session = AsyncMock()
        session.execute.side_effect = RuntimeError("db down")
        mock_session_factory.return_value.__aenter__.return_value = session

        # FTS leg degrades gracefully — hybrid continues vector-only
        assert await _fts_leg("query", top_k=5, lang_filter=None) == []

    @patch("app.core.retrieval.async_session")
    async def test_punctuated_input_is_passed_raw_to_websearch(self, mock_session_factory):
        session = AsyncMock()
        session.execute.return_value = MagicMock(all=MagicMock(return_value=[]))
        mock_session_factory.return_value.__aenter__.return_value = session

        raw = "Q3 & revenue? it's a:b"
        await _fts_leg(raw, top_k=5, lang_filter=None)
        args, _ = session.execute.call_args
        sql = args[0].text
        assert "websearch_to_tsquery('simple', :q)" in sql
        assert "to_tsquery('simple', :q)" not in sql.replace("websearch_to_tsquery('simple', :q)", "")
        assert "text_tsv" in sql
        assert args[1]["q"] == raw

    @patch("app.core.retrieval.async_session")
    async def test_lang_filter_bound(self, mock_session_factory):
        session = AsyncMock()
        session.execute.return_value = MagicMock(all=MagicMock(return_value=[]))
        mock_session_factory.return_value.__aenter__.return_value = session

        await _fts_leg("مرحبا", top_k=5, lang_filter="ar")
        args, _ = session.execute.call_args
        params = args[1]
        assert params["lang"] == "ar"
