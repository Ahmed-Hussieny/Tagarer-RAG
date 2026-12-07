"""Document recommendation engine.

- Content-based: the user profile is the mean embedding of their recent queries,
  matched against the corpus by vector search, grouped by document.
- Cold start (fewer than 10 queries): the user's own recent documents, then
  globally popular documents from the query log.
- Collaborative-lite: documents other users asked about in the last 7 days get
  a small popularity boost. No matrix factorisation is used.
"""

from __future__ import annotations

import logging
from datetime import UTC

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.embeddings import generate_embedding
from app.core.retrieval import _vector_leg
from app.models.document import Document, DocumentStatus
from app.models.query import Query

logger = logging.getLogger(__name__)

COLD_START_QUERY_THRESHOLD = 10
TOP_DOCS_LIMIT = 8


async def _recent_query_texts(db: AsyncSession, user_id: str, limit: int = 20) -> list[str]:
    result = await db.execute(
        select(Query.query_text).where(Query.user_id == user_id).order_by(Query.created_at.desc()).limit(limit)
    )
    return [row[0] for row in result.all() if row[0]]


async def _user_documents(db: AsyncSession, user_id: str, limit: int = TOP_DOCS_LIMIT) -> list[dict]:
    result = await db.execute(
        select(Document)
        .where(Document.user_id == user_id, Document.status == DocumentStatus.INDEXED)
        .order_by(Document.created_at.desc())
        .limit(limit)
    )
    return [
        {"document_id": d.id, "title": d.filename, "score": 1.0, "reason": "recent"} for d in result.scalars().all()
    ]


async def _popular_documents(db: AsyncSession, user_id: str, limit: int = TOP_DOCS_LIMIT) -> list[dict]:
    """Global popularity: docs most queried by all users in the last 7 days.

    `Query` has no `document_id` column — document references live in the
    `sources` JSON text column (list of {document_id, ...}), so we parse it.
    """
    import json
    from datetime import datetime, timedelta

    week_ago = datetime.now(UTC) - timedelta(days=7)
    rows = await db.execute(
        select(Query.sources).where(Query.sources.is_not(None), Query.created_at >= week_ago).limit(1000)
    )
    counts: dict[str, int] = {}
    for (sources_json,) in rows.all():
        if sources_json is None:
            continue
        try:
            sources = json.loads(sources_json)
        except (TypeError, ValueError):
            continue
        if not isinstance(sources, list):
            continue
        for src in sources:
            doc_id = src.get("document_id") if isinstance(src, dict) else None
            if doc_id:
                counts[doc_id] = counts.get(doc_id, 0) + 1
    if not counts:
        return []
    visible = await db.execute(
        select(Document.id).where(
            Document.id.in_(counts),
            (Document.is_shared.is_(True)) | (Document.user_id == user_id),
        )
    )
    visible_ids = {row[0] for row in visible.all()}
    ranked = [(doc_id, count) for doc_id, count in counts.items() if doc_id in visible_ids]
    ranked.sort(key=lambda item: item[1], reverse=True)
    return [{"document_id": doc_id, "title": doc_id, "score": count, "reason": "popular"} for doc_id, count in ranked[:limit]]


async def _content_based(query_texts: list[str], user_id: str | None = None, top_k: int = TOP_DOCS_LIMIT) -> list[dict]:
    """Embed the user's queries, average into a profile, search the corpus."""
    import asyncio

    if not query_texts:
        return []
    try:
        vectors = await asyncio.gather(*[asyncio.to_thread(generate_embedding, q) for q in query_texts[:5]])
        if not vectors:
            return []
        profile = [sum(v[i] for v in vectors) / len(vectors) for i in range(len(vectors[0]))]
        results = await _vector_leg(query_vector=profile, top_k=top_k, lang_filter=None, entity_filter=None, user_id=user_id)
    except Exception as exc:
        logger.warning("Content-based recommendation failed: %s", exc)
        return []

    # Group chunks by document, keep the best score
    by_doc: dict[str, dict] = {}
    for res in results:
        doc_id = res.get("document_id", "")
        if not doc_id:
            continue
        if doc_id not in by_doc or res.get("score", 0) > by_doc[doc_id]["score"]:
            by_doc[doc_id] = {
                "document_id": doc_id,
                "title": doc_id,
                "score": res.get("score", 0),
                "reason": "matches your interests",
                "snippet": res.get("text", "")[:200],
            }
    ranked = sorted(by_doc.values(), key=lambda d: d["score"], reverse=True)
    return ranked[:top_k]


async def recommend_for_user(db: AsyncSession, user_id: str, top_k: int = TOP_DOCS_LIMIT) -> list[dict]:
    """Return a ranked recommendation list for a user."""
    query_texts = await _recent_query_texts(db, user_id)

    if len(query_texts) < COLD_START_QUERY_THRESHOLD:
        # Cold start: own recent docs first, then global popularity
        own = await _user_documents(db, user_id)
        popular = await _popular_documents(db, user_id, top_k - len(own))
        seen = {d["document_id"] for d in own}
        for d in popular:
            if d["document_id"] not in seen:
                own.append(d)
        return own[:top_k]

    content = await _content_based(query_texts, user_id, top_k=top_k)
    # Prefer content-based; pad with popular if short
    if len(content) < top_k:
        seen = {d["document_id"] for d in content}
        for d in await _popular_documents(db, user_id, top_k):
            if d["document_id"] not in seen:
                content.append(d)
                if len(content) >= top_k:
                    break
    return content
