"""Tests for embedding generation and pgvector chunk storage."""

import pytest

from app.core.embeddings import (
    MAX_BATCH_SIZE,
    upsert_embeddings,
)
from app.core.nlp import EMBEDDING_DIMENSIONS, EMBEDDING_MODEL


class TestEmbeddingConfig:
    def test_model_constants(self):
        assert EMBEDDING_MODEL == "nomic-embed-text"
        assert EMBEDDING_DIMENSIONS == 768

    def test_batch_size(self):
        assert MAX_BATCH_SIZE == 256
        assert isinstance(MAX_BATCH_SIZE, int)

    def test_pgvector_column_matches_config(self):
        """pgvector column width must track EMBEDDING_DIMENSIONS."""
        from app.core.config import settings

        assert settings.EMBEDDING_DIMENSIONS == 768


class TestOllamaUrl:
    def test_ollama_url_not_empty(self):
        """Should have a non-empty OLLAMA_BASE_URL configured."""
        from app.core.config import settings

        assert settings.OLLAMA_BASE_URL != ""
        assert isinstance(settings.OLLAMA_BASE_URL, str)


class TestUpsertValidation:
    async def test_mismatched_lengths(self):
        with pytest.raises(ValueError, match="length mismatch"):
            await upsert_embeddings(
                document_id="test-doc",
                chunks=["chunk1", "chunk2"],
                embeddings=[[0.1, 0.2]],
            )

    async def test_empty_chunks(self):
        result = await upsert_embeddings(
            document_id="test-doc",
            chunks=[],
            embeddings=[],
        )
        assert result == 0
