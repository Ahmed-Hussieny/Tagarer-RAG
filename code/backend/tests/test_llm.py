"""Tests for the Ollama LLM wrapper."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest

from app.core.llm import LLMProviderError, OllamaLLM, OpenAILLM, _count_message_tokens, _estimate_tokens, create_llm

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def llm():
    return OllamaLLM(base_url="http://localhost:11434", model="test-model", timeout=5)


@pytest.fixture
def sample_messages():
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ]


def _make_mock_response(status_code: int, json_data: dict | None = None):
    """Helper to create a mock httpx.Response."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = status_code
    if json_data is not None:
        mock_resp.json.return_value = json_data
    mock_resp.raise_for_status.return_value = None
    if status_code >= 400:
        mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"{status_code} Error", request=MagicMock(), response=mock_resp
        )
    return mock_resp


# ---------------------------------------------------------------------------
# OllamaLLM class tests
# ---------------------------------------------------------------------------


class TestOllamaLLM:
    def test_init_defaults(self):
        llm = OllamaLLM()
        assert llm.base_url == "http://localhost:11434"
        assert llm.model == "qwen2.5:1.5b-instruct"
        assert llm.timeout == 180

    def test_init_custom(self):
        llm = OllamaLLM(base_url="http://custom:8080", model="llama3", timeout=30)
        assert llm.base_url == "http://custom:8080"
        assert llm.model == "llama3"
        assert llm.timeout == 30

    def test_init_trailing_slash_stripped(self):
        llm = OllamaLLM(base_url="http://localhost:11434/")
        assert llm.base_url == "http://localhost:11434"

    def test_chat_success(self, llm, sample_messages, monkeypatch):
        """Test successful chat response."""

        def mock_post(self, url, json=None, **kwargs):
            return _make_mock_response(
                200,
                {
                    "message": {"content": "The capital of France is Paris."},
                    "model": "test-model",
                },
            )

        monkeypatch.setattr(httpx.Client, "post", mock_post)

        result = llm.chat(sample_messages)
        assert result["content"] == "The capital of France is Paris."
        assert result["model"] == "test-model"
        assert "usage" in result
        assert result["usage"]["total_tokens"] > 0

    def test_chat_connection_refused(self, llm, sample_messages, monkeypatch):
        """Test fallback on connection refused."""

        def mock_post(self, url, json=None, **kwargs):
            raise httpx.ConnectError("Connection refused")

        monkeypatch.setattr(httpx.Client, "post", mock_post)

        result = llm.chat(sample_messages)
        assert "Connection refused" in result["content"]
        assert result["model"] == "test-model"
        assert result["usage"]["total_tokens"] == 0

    def test_chat_timeout(self, llm, sample_messages, monkeypatch):
        """Test fallback on timeout."""

        def mock_post(self, url, json=None, **kwargs):
            raise httpx.TimeoutException("timeout", request=MagicMock())

        monkeypatch.setattr(httpx.Client, "post", mock_post)

        result = llm.chat(sample_messages)
        assert "timed out" in result["content"].lower()

    def test_chat_404(self, llm, sample_messages, monkeypatch):
        """Test fallback on model not found."""

        def mock_post(self, url, json=None, **kwargs):
            mock_resp = _make_mock_response(404)
            raise httpx.HTTPStatusError("404", request=MagicMock(), response=mock_resp)

        monkeypatch.setattr(httpx.Client, "post", mock_post)

        result = llm.chat(sample_messages)
        assert "Model not found" in result["content"]

    def test_chat_server_error(self, llm, sample_messages, monkeypatch):
        """Test fallback on 500 error."""

        def mock_post(self, url, json=None, **kwargs):
            mock_resp = _make_mock_response(500)
            raise httpx.HTTPStatusError("500", request=MagicMock(), response=mock_resp)

        monkeypatch.setattr(httpx.Client, "post", mock_post)

        result = llm.chat(sample_messages)
        assert "Server error" in result["content"]

    def test_fallback_response(self, llm):
        result = llm._fallback_response("test error")
        assert "test error" in result["content"]
        assert result["model"] == "test-model"
        assert result["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


# ---------------------------------------------------------------------------
# Helper function tests
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_create_llm(self):
        llm = create_llm(model="custom-model")
        assert llm.model == "custom-model"
        assert isinstance(llm, OllamaLLM)

    def test_count_message_tokens(self):
        messages = [{"role": "user", "content": "hello world"}]
        count = _count_message_tokens(messages)
        assert count > 0

    def test_count_empty_messages(self):
        assert _count_message_tokens([]) == 0

    def test_estimate_tokens(self):
        tokens = _estimate_tokens("hello world")
        assert tokens > 0

    def test_estimate_empty(self):
        assert _estimate_tokens("") == 0


class TestOpenAILLM:
    def test_provider_failure_is_not_returned_as_an_answer(self, monkeypatch):
        llm = OpenAILLM(base_url="https://example.test/v1", model="gpt-5.4-mini", timeout=1)

        def mock_post(self, url, json=None, **kwargs):
            raise httpx.ConnectError("offline")

        monkeypatch.setattr(httpx.Client, "post", mock_post)
        with pytest.raises(LLMProviderError, match="connection failed"):
            llm.chat([{"role": "user", "content": "hello"}])


def test_reasoning_model_gets_room_for_reasoning_beside_the_answer(monkeypatch):
    """A hard question once spent the whole limit on reasoning and came back empty."""
    import httpx

    from app.core import llm as module

    sent = []

    def post(_self, url, *, json, headers):
        sent.append(json)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", post)
    for effort, model in (("medium", "gpt-5.4-mini"), ("none", "gpt-5.4-mini"), ("medium", "gpt-4o-mini")):
        monkeypatch.setattr(module.settings, "OPENAI_REASONING_EFFORT", effort)
        module.OpenAILLM(model=model).chat([{"role": "user", "content": "x"}], max_tokens=2048)
    assert [p.get("max_completion_tokens", p.get("max_tokens")) for p in sent] == [8048, 2048, 2048]
