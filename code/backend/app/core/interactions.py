"""Adaptive ranking.

Collects user interaction events (clicks, saves, dwells) and applies a per-user
rerank boost at query time. Documents the user engaged with get a score boost
that decays with age. The boost is additive; no learned ranking model is used.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.interaction import INTERACTION_WEIGHTS, Interaction

logger = logging.getLogger(__name__)

BOOST_CAP = 0.25  # max score addition from personalization
DECAY_DAYS = 14  # interactions older than this stop boosting


async def log_interaction(
    db: AsyncSession,
    user_id: str,
    document_id: str,
    event_type: str,
) -> bool:
    """Record one interaction event. Never raises — tracking must not break UX."""
    try:
        weight = INTERACTION_WEIGHTS.get(event_type, 1.0)
        db.add(
            Interaction(
                user_id=user_id,
                document_id=document_id,
                event_type=event_type,
                weight=weight,
            )
        )
        await db.commit()
        return True
    except Exception as exc:
        logger.warning("Failed to log interaction: %s", exc)
        await db.rollback()
        return False


async def _user_boosts(db: AsyncSession, user_id: str) -> dict[str, float]:
    """Return {document_id: boost} for docs the user recently engaged with."""
    cutoff = datetime.now(UTC) - timedelta(days=DECAY_DAYS)
    rows = await db.execute(
        select(Interaction.document_id, Interaction.weight).where(
            Interaction.user_id == user_id, Interaction.created_at >= cutoff
        )
    )
    boosts: dict[str, float] = {}
    for doc_id, weight in rows.all():
        # Cap per-doc weight so a single save doesn't dominate
        boosts[doc_id] = min(boosts.get(doc_id, 0.0) + weight, 3.0)
    return boosts


async def rerank_for_user(
    db: AsyncSession,
    user_id: str,
    results: list[dict],
) -> list[dict]:
    """Add a personalized score boost to search/QA results (in place-ish).

    Returns a new list sorted by boosted score. Boosts decay with
    interaction age and are capped so personalization never overrides
    raw relevance entirely.
    """
    if not results:
        return results
    try:
        boosts = await _user_boosts(db, user_id)
    except Exception as exc:
        logger.warning("Rerank failed: %s", exc)
        return results
    if not boosts:
        return results

    for res in results:
        doc_id = res.get("document_id", "")
        boost = boosts.get(doc_id, 0.0)
        if boost:
            base = float(res.get("score", 0.0))
            res["score"] = base + min(BOOST_CAP, boost * 0.02)
            res["personalized"] = True
    return sorted(results, key=lambda r: r.get("score", 0.0), reverse=True)
