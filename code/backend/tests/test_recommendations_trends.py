"""Tests for recommendations (S3.1) and trend detection (S3.2)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.recommendations import _content_based, recommend_for_user
from app.core.trends import _change_pct, _extract_topics, detect_trends


class TestTopicExtraction:
    def test_stopwords_removed(self):
        topics = _extract_topics("What is the revenue for 2026?")
        assert "what" not in topics
        assert "the" not in topics
        assert "revenue" in topics

    def test_arabic_keywords(self):
        topics = _extract_topics("ما هو نمو السوق في الشرق الأوسط")
        assert len(topics) >= 1

    def test_empty(self):
        assert _extract_topics("") == []


class TestChangePct:
    def test_growth(self):
        assert _change_pct(12, 10) == pytest.approx(0.2)

    def test_decline(self):
        assert _change_pct(8, 10) == pytest.approx(-0.2)

    def test_prev_zero_no_div_error(self):
        assert _change_pct(5, 0) == 5.0


class TestDetectTrends:
    @pytest.mark.asyncio
    async def test_no_queries(self):
        db = AsyncMock()
        db.execute.return_value = MagicMock(all=MagicMock(return_value=[]))
        result = await detect_trends(db)
        assert result["topics"] == []
        assert "drift" in result

    @pytest.mark.asyncio
    async def test_emerging_topic(self):
        db = AsyncMock()
        # Two window queries: current window has "revenue" x4, previous has x1
        current_rows = [("revenue growth analysis",), ("revenue is up",), ("revenue trends",), ("revenue again",)]
        prev_rows = [("revenue basics",)]
        db.execute.side_effect = [
            MagicMock(all=MagicMock(return_value=current_rows)),
            MagicMock(all=MagicMock(return_value=prev_rows)),
        ]
        result = await detect_trends(db)
        revenue = next(t for t in result["topics"] if t["topic"] == "revenue")
        assert revenue["emerging"] is True
        assert revenue["change_pct"] > 0.2


class TestContentBased:
    @patch("app.core.recommendations.generate_embedding")
    @patch("app.core.recommendations._vector_leg", new_callable=AsyncMock)
    async def test_no_query_texts(self, mock_leg, mock_embed):
        assert await _content_based([]) == []

    @patch("app.core.recommendations.generate_embedding")
    @patch("app.core.recommendations._vector_leg", new_callable=AsyncMock)
    async def test_returns_grouped_results(self, mock_leg, mock_embed):
        # generate_embedding is called via asyncio.to_thread — wrap it
        mock_embed.side_effect = lambda q: [0.1] * 10
        mock_leg.return_value = [
            {"document_id": "d1", "chunk_index": 0, "text": "chunk a", "score": 0.9},
            {"document_id": "d1", "chunk_index": 1, "text": "chunk b", "score": 0.8},
            {"document_id": "d2", "chunk_index": 0, "text": "chunk c", "score": 0.7},
        ]
        result = await _content_based(["what is ai"])
        assert len(result) == 2
        assert result[0]["document_id"] == "d1"

    @patch("app.core.recommendations.generate_embedding")
    @patch("app.core.recommendations._vector_leg", new_callable=AsyncMock)
    async def test_search_failure_returns_empty(self, mock_leg, mock_embed):
        mock_embed.side_effect = lambda q: [0.1] * 10
        mock_leg.side_effect = RuntimeError("pg down")
        assert await _content_based(["query"]) == []


class TestRecommendForUser:
    @pytest.mark.asyncio
    @patch("app.core.recommendations._popular_documents")
    @patch("app.core.recommendations._user_documents")
    @patch("app.core.recommendations._recent_query_texts")
    async def test_cold_start(self, mock_texts, mock_user_docs, mock_popular):
        mock_texts.return_value = ["only", "three", "queries"]
        mock_user_docs.return_value = [{"document_id": "mine", "title": "mine", "score": 1.0}]
        mock_popular.return_value = [{"document_id": "hot", "title": "hot", "score": 5.0}]
        db = AsyncMock()
        recs = await recommend_for_user(db, "u1")
        doc_ids = {r["document_id"] for r in recs}
        assert "mine" in doc_ids
        assert "hot" in doc_ids

    @pytest.mark.asyncio
    @patch("app.core.recommendations._content_based")
    @patch("app.core.recommendations._popular_documents")
    @patch("app.core.recommendations._recent_query_texts")
    async def test_content_based_path(self, mock_texts, mock_popular, mock_content):
        mock_texts.return_value = [f"query {i}" for i in range(12)]
        mock_content.return_value = [{"document_id": "rec1", "title": "rec1", "score": 0.9, "reason": "matches"}]
        db = AsyncMock()
        recs = await recommend_for_user(db, "u1", top_k=5)
        assert recs[0]["document_id"] == "rec1"
        mock_content.assert_called_once()
