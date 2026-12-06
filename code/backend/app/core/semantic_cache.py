"""Semantic cache for Q&A responses, backed by Redis.

A cached answer is replayed only when the cosine similarity between the query
embedding and a cached query's embedding is at least SEMANTIC_CACHE_THRESHOLD
(default 0.97) and the request parameters match exactly. Entries expire after
24 hours and are keyed by CACHE_VERSION.

The lookup is a linear scan over cached entries. The number of entries is
bounded, which keeps the scan cheap at the current scale.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from typing import Any

from app.core.config import settings
from app.core.metrics import CACHE_HITS, CACHE_MISSES

logger = logging.getLogger(__name__)

CACHE_MAX_ENTRIES = 500
CACHE_TTL_SECONDS = 86400  # 24h
# Bump when the cached payload shape or scoring logic changes: entries store a
# whole response (answer + sources + confidence), so a stale entry would keep
# serving values computed by older code until its TTL expires.
CACHE_VERSION = "v3"

_redis = None


def _get_redis():
    global _redis
    if _redis is None:
        import redis

        _redis = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _redis


def _key(embedding: list[float], params: dict[str, Any] | None = None) -> str:
    material = json.dumps([embedding, params or {}], sort_keys=True)
    digest = hashlib.sha256(material.encode()).hexdigest()
    return f"tagarer:qcache:{CACHE_VERSION}:{digest}"


def _pattern() -> str:
    return f"tagarer:qcache:{CACHE_VERSION}:*"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def get_cached(query_embedding: list[float], params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return cached response if a semantically-similar query with the same params exists.

    `params` holds every request option that changes the answer (lang, top_k,
    model, use_hybrid, ...). Entries only hit when their params match exactly.
    """
    wanted = params or {}
    try:
        r = _get_redis()
        keys = list(r.keys(_pattern()))
        if not keys:
            CACHE_MISSES.inc()
            return None
        best_key, best_score = None, -1.0
        for k in keys:
            raw = r.get(k)
            if not raw:
                continue
            entry = json.loads(raw)
            if (entry.get("params") or {}) != wanted:
                continue
            score = _cosine(query_embedding, entry.get("embedding", []))
            if score > best_score:
                best_score, best_key = score, k
        if best_key and best_score >= settings.SEMANTIC_CACHE_THRESHOLD:
            entry = json.loads(r.get(best_key))
            # Refresh TTL on hit
            r.expire(best_key, CACHE_TTL_SECONDS)
            CACHE_HITS.inc()
            logger.info("Semantic cache hit (cos=%.3f)", best_score)
            return entry.get("response")
    except Exception as exc:
        logger.warning("Cache get failed: %s", exc)
    CACHE_MISSES.inc()
    return None


def set_cached(
    query_embedding: list[float],
    query: str,
    response: dict[str, Any],
    params: dict[str, Any] | None = None,
) -> None:
    """Store a response for future semantic hits (same `params` only)."""
    try:
        r = _get_redis()
        key = _key(query_embedding, params)
        entry = {
            "query": query[:500],
            "embedding": query_embedding,
            "params": params or {},
            "response": response,
            "ts": time.time(),
        }
        r.set(key, json.dumps(entry), ex=CACHE_TTL_SECONDS)
        # Prune to CACHE_MAX_ENTRIES (oldest first) — parse each key once
        all_keys = r.keys(_pattern())
        timestamps = []
        for k in all_keys:
            raw = r.get(k)
            if raw:
                try:
                    timestamps.append((json.loads(raw).get("ts", 0), k))
                except (ValueError, TypeError):
                    timestamps.append((0, k))
        timestamps.sort()
        for old_ts, old in timestamps[: max(0, len(timestamps) - CACHE_MAX_ENTRIES)]:
            r.delete(old)
    except Exception as exc:
        logger.warning("Cache set failed: %s", exc)
