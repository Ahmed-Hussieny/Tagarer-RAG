"""Tests for retrieval: async vector/FTS legs, hybrid RRF."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

from app.core.retrieval import (
    _fts_leg,
    _vector_leg,
    hybrid_search,
    search_documents,
)


class TestSearchDocuments:
    async def test_empty_query(self):
        assert await search_documents("") == []

    @patch("app.core.retrieval._vector_leg", new_callable=AsyncMock)
    @patch("app.core.retrieval.generate_embedding")
    async def test_vector_only_path(self, mock_embed, mock_leg):
        mock_embed.return_value = [0.1] * 768
        mock_leg.return_value = [
            {
                "text": "test doc",
                "document_id": "doc1",
                "chunk_index": 0,
                "language": "en",
                "score": 0.95,
                "token_count": 10,
            }
        ]
        result = await search_documents("test query", top_k=5)
        assert len(result) == 1
        assert result[0]["text"] == "test doc"
        mock_leg.assert_awaited_once()


class TestHybridSearch:
    async def test_empty_query(self):
        assert await hybrid_search("") == []

    @patch("app.core.retrieval._fts_leg", new_callable=AsyncMock)
    @patch("app.core.retrieval._vector_leg", new_callable=AsyncMock)
    @patch("app.core.retrieval.generate_embedding")
    async def test_rrf_fusion_prefers_both_legs(self, mock_embed, mock_vec, mock_fts):
        """A chunk hit by BOTH legs must outrank chunks hit by only one."""
        mock_embed.return_value = [0.1] * 768
        base = {"language": "en", "token_count": 10}
        mock_vec.return_value = [
            {"document_id": "d1", "chunk_index": 0, "text": "both", "score": 0.9, **base},
            {"document_id": "d1", "chunk_index": 1, "text": "vec only", "score": 0.85, **base},
        ]
        mock_fts.return_value = [
            {"document_id": "d1", "chunk_index": 0, "text": "both", "score": 0.7, **base},
            {"document_id": "d2", "chunk_index": 0, "text": "fts only", "score": 0.6, **base},
        ]
        result = await hybrid_search("test query", top_k=3)
        assert result[0]["document_id"] == "d1" and result[0]["chunk_index"] == 0
        # RRF scores in a sensible band, not legacy near-constant 0.03
        assert 0.015 < result[0]["score"] < 0.05
        # retrieval_score carries real similarity, NOT the fused rank score
        assert result[0]["retrieval_score"] == 0.9  # cosine wins
        assert result[0]["retrieval_score"] != result[0]["score"]
        # FTS-only chunk: ts_rank normalized against the leg's best hit (0.6/0.7)
        fts_only = next(r for r in result if r["document_id"] == "d2")
        assert fts_only["retrieval_score"] == 0.857143

    @patch("app.core.retrieval._fts_leg", new_callable=AsyncMock)
    @patch("app.core.retrieval._vector_leg", new_callable=AsyncMock)
    @patch("app.core.retrieval.generate_embedding")
    async def test_fts_failure_degrades_to_vector(self, mock_embed, mock_vec, mock_fts):
        mock_embed.return_value = [0.1] * 768
        mock_vec.return_value = [
            {"document_id": "d1", "chunk_index": 0, "text": "vec", "score": 0.9, "language": "en", "token_count": 5}
        ]
        mock_fts.side_effect = Exception("fts down")
        result = await hybrid_search("test query", top_k=5)
        assert len(result) == 1


class TestVectorLeg:
    async def test_legs_are_awaitable(self):
        # Signature sanity: legs are coroutines taking the documented args
        import inspect

        assert inspect.iscoroutinefunction(_vector_leg)
        assert inspect.iscoroutinefunction(_fts_leg)
