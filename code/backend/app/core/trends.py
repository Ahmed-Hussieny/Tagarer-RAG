"""Trend detection.

Topics are the frequent keywords in the query log (stopwords removed, capped),
found by sliding-window frequency analysis. This is keyword counting, not topic
modelling.

  - Window A is the queries of the last 7 days; window B is the 7 days before.
  - Change % = (A - B) / max(B, 1). Emerging = change above 20% and A >= 3.
  - Drift = the top topic set changes by more than 50% between windows, which
    suggests a shift in corpus or user interest and a re-index review.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.query import Query

logger = logging.getLogger(__name__)

EMERGING_THRESHOLD = 0.20  # 20% frequency change in 7 days
MIN_OCCURRENCES = 3
MAX_TOPICS = 10
STOPWORDS = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "how",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "should",
    "have",
    "has",
    "had",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "about",
    "from",
    "by",
    "and",
    "or",
    "not",
    "it",
    "this",
    "that",
    "these",
    "those",
    "i",
    "you",
    "we",
    "they",
    "he",
    "she",
    "me",
    "my",
    "your",
    "our",
    "their",
    "please",
    "tell",
    "give",
    "show",
    "find",
    "summarize",
    "explain",
    "ال",
    "في",
    "من",
    "على",
    "ما",
    "هو",
    "هي",
    "هل",
    "كيف",
    "لماذا",
    "أين",
    "متى",
    "اذكر",
    "اشرح",
    "لخص",
    "أريد",
}


def _extract_topics(text: str) -> list[str]:
    """Tokenize into lowercased words, drop stopwords and short tokens."""
    words = re.findall(r"[A-Za-z\u0600-\u06FF]{3,}", (text or "").lower())
    return [w for w in words if w not in STOPWORDS]


def _window_count(db_rows) -> Counter:
    counts: Counter = Counter()
    for row in db_rows:
        if row and row[0]:
            counts.update(_extract_topics(row[0]))
    return counts


def _change_pct(current: int, previous: int) -> float:
    base = max(previous, 1)
    return (current - previous) / base


async def detect_trends(db: AsyncSession, user_id: str | None = None) -> dict:
    """Compute topic trends over two 7-day sliding windows.

    Args:
        db: Async session.
        user_id: If given, trends scoped to that user; else global.

    Returns:
        {"window_start", "window_end", "drift", "topics": [...]}
    """
    now = datetime.now(UTC)
    window_a_start = now - timedelta(days=7)  # current window
    window_b_start = now - timedelta(days=14)  # previous window

    def _stmt(from_ts, to_ts):
        stmt = select(Query.query_text).where(Query.created_at >= from_ts, Query.created_at < to_ts)
        if user_id:
            stmt = stmt.where(Query.user_id == user_id)
        return stmt

    current_rows = (await db.execute(_stmt(window_a_start, now))).all()
    previous_rows = (await db.execute(_stmt(window_b_start, window_a_start))).all()

    current = _window_count(current_rows)
    previous = _window_count(previous_rows)

    topics = []
    for topic, cnt in current.most_common(MAX_TOPICS):
        if cnt < MIN_OCCURRENCES:
            continue
        prev = previous.get(topic, 0)
        change = _change_pct(cnt, prev)
        topics.append(
            {
                "topic": topic,
                "current": cnt,
                "previous": prev,
                "change_pct": round(change, 3),
                "emerging": change > EMERGING_THRESHOLD and cnt >= MIN_OCCURRENCES,
            }
        )

    # Drift: how much the top-topic set changed between windows
    prev_top = {t for t, _ in previous.most_common(MAX_TOPICS)}
    cur_top = {t for t, _ in current.most_common(MAX_TOPICS)}
    union = prev_top | cur_top
    drift = round(len(prev_top - cur_top) / max(len(union), 1), 3) if union else 0.0

    return {
        "window_start": window_a_start.isoformat(),
        "window_end": now.isoformat(),
        "drift": drift,
        "topics": sorted(topics, key=lambda t: t["change_pct"], reverse=True),
    }
