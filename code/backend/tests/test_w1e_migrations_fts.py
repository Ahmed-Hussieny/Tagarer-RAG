"""Migration 003 dimension source and the FTS leg's indexed expression."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.config import settings
from app.core.retrieval import _fts_leg

VERSIONS = Path(__file__).resolve().parents[1] / "alembic" / "versions"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, VERSIONS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_migration_003_reads_embedding_dimensions(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 1536)
    assert _load("003_service_refactor").EMBEDDING_DIMENSIONS == 1536


def test_migration_004_indexes_the_queried_column():
    src = (VERSIONS / "004_fts_stored_tsvector.py").read_text(encoding="utf-8")
    assert "GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED" in src
    assert "USING gin (text_tsv)" in src


@patch("app.core.retrieval.async_session")
async def test_fts_sql_uses_indexed_expression(mock_session_factory):
    session = AsyncMock()
    session.execute.return_value = MagicMock(all=MagicMock(return_value=[]))
    mock_session_factory.return_value.__aenter__.return_value = session

    await _fts_leg("hello", top_k=5, lang_filter=None)
    sql = session.execute.call_args[0][0].text
    assert "text_tsv @@ websearch_to_tsquery('simple', :q)" in sql
    assert "ts_rank(text_tsv," in sql
    assert "to_tsvector('simple', text) @@" not in sql
