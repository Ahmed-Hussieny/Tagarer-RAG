"""Chat session memory.

Multi-turn conversation memory stored in Redis (session_id -> last N messages).
Handoff signal: when the last answer's confidence is below HANDOFF_CONFIDENCE,
the API flags `needs_human = True`.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 3600  # 1h idle
MAX_HISTORY = 10  # keep the initial question through four short follow-ups
HANDOFF_CONFIDENCE = 0.30

_redis = None


def _get_redis():
    global _redis
    if _redis is None:
        import redis

        _redis = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _redis


def _key(session_id: str) -> str:
    return f"tagarer:chat:{session_id}"


def _catalog_key(session_id: str) -> str:
    return f"tagarer:chat-catalog:{session_id}"


def new_session_id() -> str:
    return str(uuid.uuid4())


def get_history(session_id: str) -> list[dict[str, Any]]:
    """Return session messages and saved citations, oldest first."""
    try:
        raw = _get_redis().lrange(_key(session_id), 0, MAX_HISTORY - 1)
        history = []
        for item in raw:
            try:
                history.append(json.loads(item))
            except (ValueError, TypeError):
                continue
        return history
    except Exception as exc:
        logger.warning("Chat history read failed: %s", exc)
        return []


def append_message(
    session_id: str, role: str, content: str, *,
    sources: list[dict] | None = None, response_kind: str | None = None,
) -> None:
    """Append a message and trim history to MAX_HISTORY (FIFO)."""
    try:
        r = _get_redis()
        key = _key(session_id)
        message: dict[str, Any] = {"role": role, "content": content[:2000]}
        if sources:
            message["sources"] = sources[:20]
        if response_kind:
            message["response_kind"] = response_kind
        r.rpush(key, json.dumps(message))
        r.ltrim(key, -MAX_HISTORY, -1)
        r.expire(key, SESSION_TTL_SECONDS)
    except Exception as exc:
        logger.warning("Chat history write failed: %s", exc)


def get_catalog_offset(session_id: str) -> int | None:
    """Read the current shared-report catalog page for this chat session."""
    try:
        value = _get_redis().get(_catalog_key(session_id))
        return max(0, int(value)) if value is not None else None
    except Exception as exc:
        logger.warning("Chat catalog cursor read failed: %s", exc)
        return None


def set_catalog_offset(session_id: str, offset: int) -> None:
    """Store the next catalog offset with the same idle expiry as chat history."""
    try:
        _get_redis().set(_catalog_key(session_id), max(0, int(offset)), ex=SESSION_TTL_SECONDS)
    except Exception as exc:
        logger.warning("Chat catalog cursor write failed: %s", exc)


def needs_human(confidence: float | None) -> bool:
    """Low-confidence answers (or no retrieval) should escalate to a human."""
    return confidence is None or confidence < HANDOFF_CONFIDENCE
