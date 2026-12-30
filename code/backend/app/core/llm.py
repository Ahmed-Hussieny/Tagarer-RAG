"""Ollama LLM wrapper for chat completion.

Provides OllamaLLM class with retry logic, error handling,
and message formatting matching Ollama /api/chat API.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.metrics import ERROR_COUNTER, LLM_REQUEST_DURATION, LLM_TOKEN_USAGE

logger = logging.getLogger(__name__)


# PERF-QUEUE-001: bound concurrent LLM generations so indexing summaries cannot
# starve interactive QA. Callers that cannot get a slot within the queue timeout
# get LLMBusyError (mapped to HTTP 503 by the API layer).
_gate = threading.BoundedSemaphore(settings.LLM_MAX_CONCURRENCY)


# Reasoning models spend the completion limit on hidden reasoning as well; without extra room a hard question
# uses it up and returns an empty answer. Only tokens actually produced are billed.
_REASONING_ROOM = 6000


class LLMBusyError(RuntimeError):
    """No LLM slot became free within LLM_QUEUE_TIMEOUT_SECONDS."""


class LLMProviderError(RuntimeError):
    """The configured language model provider failed to produce an answer."""


@contextmanager
def _llm_slot() -> Iterator[None]:
    timeout = settings.LLM_QUEUE_TIMEOUT_SECONDS
    if not _gate.acquire(timeout=timeout):
        raise LLMBusyError(f"LLM busy: no slot free after {timeout}s")
    try:
        yield
    finally:
        _gate.release()


def _gated(fn):
    """Hold an LLM slot for the whole call (retries included)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _llm_slot():
            return fn(*args, **kwargs)

    return wrapper


def _default_model() -> str:
    """Provider-aware default: OpenAI-compatible models for prod, Ollama for dev."""
    if settings.AI_PROVIDER == "openai":
        return settings.OPENAI_LLM_MODEL
    return settings.OLLAMA_LLM_MODEL


class OllamaLLM:
    """Lightweight wrapper around Ollama chat API."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 180,
    ) -> None:
        self.base_url = (base_url or settings.OLLAMA_BASE_URL).rstrip("/")
        self.model = model or settings.OLLAMA_LLM_MODEL
        self.timeout = timeout

    @_gated
    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.RequestError)),
    )
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if settings.OLLAMA_THINK is not None:
            payload["think"] = settings.OLLAMA_THINK
        import time

        start_time = time.time()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            content = data.get("message", {}).get("content", "")
            usage = {
                "prompt_tokens": _count_message_tokens(messages),
                "completion_tokens": _estimate_tokens(content),
                "total_tokens": _count_message_tokens(messages) + _estimate_tokens(content),
            }

            # Record metrics
            duration = time.time() - start_time
            LLM_REQUEST_DURATION.labels(model=self.model, status="success").observe(duration)
            LLM_TOKEN_USAGE.labels(model=self.model, token_type="prompt").inc(usage["prompt_tokens"])
            LLM_TOKEN_USAGE.labels(model=self.model, token_type="completion").inc(usage["completion_tokens"])
            LLM_TOKEN_USAGE.labels(model=self.model, token_type="total").inc(usage["total_tokens"])

            return {"content": content, "model": self.model, "usage": usage}
        except httpx.ConnectError as exc:
            duration = time.time() - start_time
            LLM_REQUEST_DURATION.labels(model=self.model, status="error").observe(duration)
            ERROR_COUNTER.labels(endpoint="llm.chat", error_type="ConnectError").inc()
            logger.warning("Ollama connection refused at %s: %s", self.base_url, exc)
            return self._fallback_response("Connection refused")
        except httpx.TimeoutException as exc:
            duration = time.time() - start_time
            LLM_REQUEST_DURATION.labels(model=self.model, status="error").observe(duration)
            ERROR_COUNTER.labels(endpoint="llm.chat", error_type="TimeoutException").inc()
            logger.warning("Ollama timeout after %ss: %s", self.timeout, exc)
            return self._fallback_response("Request timed out")
        except httpx.HTTPStatusError as exc:
            duration = time.time() - start_time
            LLM_REQUEST_DURATION.labels(model=self.model, status="error").observe(duration)
            ERROR_COUNTER.labels(endpoint="llm.chat", error_type=f"HTTP{exc.response.status_code}").inc()
            logger.warning("Ollama HTTP error %s: %s", exc.response.status_code, exc)
            if exc.response.status_code == 404:
                return self._fallback_response("Model not found on server")
            return self._fallback_response("Server error")
        except Exception as exc:
            duration = time.time() - start_time
            LLM_REQUEST_DURATION.labels(model=self.model, status="error").observe(duration)
            ERROR_COUNTER.labels(endpoint="llm.chat", error_type=type(exc).__name__).inc()
            logger.error("Unexpected Ollama error: %s", exc, exc_info=True)
            return self._fallback_response("Internal error")

    def _fallback_response(self, reason: str) -> dict[str, Any]:
        return {
            "content": (f"I'm sorry, I couldn't process your request right now. (Reason: {reason})"),
            "model": self.model,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


def _count_message_tokens(messages: list[dict[str, str]]) -> int:
    try:
        from app.core.nlp import count_tokens

        total = 0
        for msg in messages:
            total += count_tokens(msg.get("content", ""))
            total += 4
        return total
    except Exception:
        # Keep token accounting useful when the optional tokenizer data is not
        # available (for example, in an offline container).
        return sum(len(msg.get("content", "")) // 4 + 4 for msg in messages)


def _estimate_tokens(text: str) -> int:
    try:
        from app.core.nlp import count_tokens

        return count_tokens(text)
    except Exception:
        return len(text) // 4


class OpenAILLM:
    """OpenAI-compatible chat completions client (production provider).

    Works against any OpenAI-compatible endpoint (OpenAI, Azure OpenAI,
    Groq, OpenRouter, vLLM, ...) via plain httpx — no SDK required.
    Keeps the same interface as OllamaLLM so callers are provider-agnostic.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 180,
    ) -> None:
        self.base_url = (base_url or settings.OPENAI_BASE_URL).rstrip("/")
        self.model = model or settings.OPENAI_LLM_MODEL
        self.timeout = timeout

    @_gated
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        is_gpt_54 = self.model.startswith("gpt-5.4")
        if is_gpt_54 and settings.OPENAI_REASONING_EFFORT != "none":
            max_tokens += _REASONING_ROOM
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens" if is_gpt_54 else "max_tokens": max_tokens,
            "stream": False,
        }
        if is_gpt_54:
            payload["reasoning_effort"] = settings.OPENAI_REASONING_EFFORT
            # GPT-5.4 only accepts temperature with reasoning_effort="none".
            if settings.OPENAI_REASONING_EFFORT == "none":
                payload["temperature"] = temperature
        else:
            payload["temperature"] = temperature
        headers = {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"}
        import time

        start_time = time.time()
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            content = data["choices"][0]["message"]["content"] or ""
            if data["choices"][0].get("finish_reason") == "length":
                logger.warning("LLM answer cut by the completion limit (model=%s, empty=%s)", self.model, not content)
            usage = data.get("usage") or {}
            usage = {
                "prompt_tokens": usage.get("prompt_tokens", _count_message_tokens(messages)),
                "completion_tokens": usage.get("completion_tokens", _estimate_tokens(content)),
                "total_tokens": usage.get(
                    "total_tokens",
                    _count_message_tokens(messages) + _estimate_tokens(content),
                ),
            }

            duration = time.time() - start_time
            LLM_REQUEST_DURATION.labels(model=self.model, status="success").observe(duration)
            LLM_TOKEN_USAGE.labels(model=self.model, token_type="prompt").inc(usage["prompt_tokens"])
            LLM_TOKEN_USAGE.labels(model=self.model, token_type="completion").inc(usage["completion_tokens"])
            LLM_TOKEN_USAGE.labels(model=self.model, token_type="total").inc(usage["total_tokens"])

            return {"content": content, "model": self.model, "usage": usage}
        except httpx.ConnectError as exc:
            logger.warning("LLM connection refused at %s: %s", self.base_url, exc)
            raise LLMProviderError("LLM provider connection failed") from exc
        except httpx.TimeoutException as exc:
            logger.warning("LLM timeout after %ss: %s", self.timeout, exc)
            raise LLMProviderError("LLM provider timed out") from exc
        except httpx.HTTPStatusError as exc:
            logger.warning("LLM HTTP error %s: %s", exc.response.status_code, exc)
            raise LLMProviderError(f"LLM provider returned HTTP {exc.response.status_code}") from exc
        except Exception as exc:
            logger.error("Unexpected LLM error: %s", exc, exc_info=True)
            raise LLMProviderError("LLM provider request failed") from exc

    def _fallback_response(self, reason: str) -> dict[str, Any]:
        return {
            "content": (f"I'm sorry, I couldn't process your request right now. (Reason: {reason})"),
            "model": self.model,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }


def create_llm(
    model: str | None = None,
    base_url: str | None = None,
    timeout: int = 180,
):
    """Factory: returns the provider-appropriate LLM client."""
    if settings.AI_PROVIDER == "openai":
        return OpenAILLM(base_url=base_url, model=model, timeout=timeout)
    return OllamaLLM(base_url=base_url, model=model, timeout=timeout)


def route_model(query: str, explicit: str | None = None) -> str:
    """Pick a model by query complexity.

    Lazy heuristic: short queries (< 12 tokens) → fast model; else big model.
    Falls back to the explicit/default model when routing models are unset.
    """
    if explicit:
        return explicit
    tokens = len(query.split())
    if tokens <= 12 and settings.LLM_FAST_MODEL:
        return settings.LLM_FAST_MODEL
    if tokens > 12 and settings.LLM_BIG_MODEL:
        return settings.LLM_BIG_MODEL
    return _default_model()
