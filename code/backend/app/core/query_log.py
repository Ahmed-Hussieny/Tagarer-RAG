"""Query logging: writes a Query row per Q&A call or search.

The row is written through its own database session, so a logging failure can
never commit or roll back the caller's work or its credit charge.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.core.database import async_session
from app.models.query import Query

logger = logging.getLogger(__name__)


def _jsonable(obj: Any) -> Any:
    """Serialize pydantic models (e.g. SearchResult) and anything else safely."""
    return obj.model_dump() if hasattr(obj, "model_dump") else str(obj)


async def log_query(
    *,
    user_id: str,
    query_text: str,
    query_language: str = "en",
    response_text: str | None = None,
    sources: list | None = None,
    confidence_score: float | None = None,
    latency_ms: int | None = None,
    tokens_used: int | None = None,
    cost: float | None = None,
    model_used: str | None = None,
    cache_hit: bool = False,
) -> None:
    """Persist one query record. Never raises — analytics must not break the request.

    Uses its own session so it can never commit or roll back the caller's work
    (e.g. a credit deduction that is already billed).
    """
    try:
        row = Query(
            user_id=user_id,
            query_text=query_text[:2000],
            query_language=query_language,
            response_text=response_text[:5000] if response_text else None,
            sources=json.dumps(sources, ensure_ascii=False, default=_jsonable)[:5000] if sources else None,
            confidence_score=confidence_score,
            latency_ms=latency_ms,
            tokens_used=tokens_used,
            cost=cost,
            model_used=model_used,
            cache_hit=cache_hit,
        )
        async with async_session() as db:
            db.add(row)
            await db.commit()
    except Exception as exc:
        logger.warning("Failed to log query: %s", exc)
