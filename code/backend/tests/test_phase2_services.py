"""Tests for Phase 2 model routing (S2.8) and query logging (S2.10)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.core.llm import create_llm, route_model
from app.core.query_log import log_query


class TestRouteModel:
    def test_explicit_model_wins(self, monkeypatch):
        monkeypatch.setattr("app.core.llm.settings.LLM_FAST_MODEL", "fast")
        monkeypatch.setattr("app.core.llm.settings.LLM_BIG_MODEL", "big")
        assert route_model("short", explicit="custom") == "custom"

    def test_short_query_uses_fast_model(self, monkeypatch):
        monkeypatch.setattr("app.core.llm.settings.LLM_FAST_MODEL", "qwen:0.5b")
        monkeypatch.setattr("app.core.llm.settings.LLM_BIG_MODEL", "qwen:32b")
        assert route_model("what is ai?") == "qwen:0.5b"

    def test_long_query_uses_big_model(self, monkeypatch):
        monkeypatch.setattr("app.core.llm.settings.LLM_FAST_MODEL", "qwen:0.5b")
        monkeypatch.setattr("app.core.llm.settings.LLM_BIG_MODEL", "qwen:32b")
        long_q = " ".join(["word"] * 20)
        assert route_model(long_q) == "qwen:32b"

    def test_no_routing_models_falls_back_to_default(self, monkeypatch):
        monkeypatch.setattr("app.core.llm.settings.AI_PROVIDER", "ollama")
        monkeypatch.setattr("app.core.llm.settings.OLLAMA_LLM_MODEL", "gemma:local")
        monkeypatch.setattr("app.core.llm.settings.LLM_FAST_MODEL", "")
        monkeypatch.setattr("app.core.llm.settings.LLM_BIG_MODEL", "")
        assert route_model("short") == "gemma:local"
        assert route_model(" ".join(["word"] * 20)) == "gemma:local"

    @pytest.mark.parametrize(("provider", "want"), [("ollama", "gemma:local"), ("openai", "gpt-hosted")])
    def test_unspecified_model_follows_provider(self, monkeypatch, provider, want):
        # Summaries and HyDE call create_llm() without a model; a hardcoded Ollama
        # name used to leak into the OpenAI client.
        monkeypatch.setattr("app.core.llm.settings.AI_PROVIDER", provider)
        monkeypatch.setattr("app.core.llm.settings.OLLAMA_LLM_MODEL", "gemma:local")
        monkeypatch.setattr("app.core.llm.settings.OPENAI_LLM_MODEL", "gpt-hosted")
        monkeypatch.setattr("app.core.llm.settings.OPENAI_API_KEY", "sk-test")
        assert create_llm().model == want


class TestLogQuery:
    @pytest.fixture
    def session(self):
        db = AsyncMock()
        db.add = MagicMock()  # Session.add is sync
        with patch("app.core.query_log.async_session") as factory:
            factory.return_value.__aenter__.return_value = db
            yield db

    @pytest.mark.asyncio
    async def test_writes_query_row(self, session):
        await log_query(user_id="u1", query_text="hello", response_text="hi")
        session.add.assert_called_once()
        created = session.add.call_args[0][0]
        assert created.user_id == "u1"
        assert created.query_text == "hello"
        assert created.cache_hit is False
        session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_truncates_long_text(self, session):
        await log_query(user_id="u1", query_text="x" * 5000, response_text="y" * 9000)
        created = session.add.call_args[0][0]
        assert len(created.query_text) <= 2000
        assert len(created.response_text) <= 5000

    @pytest.mark.asyncio
    async def test_never_raises_on_db_error(self, session):
        session.commit.side_effect = RuntimeError("db down")
        # Must not raise — analytics must not break the request
        await log_query(user_id="u1", query_text="q")
