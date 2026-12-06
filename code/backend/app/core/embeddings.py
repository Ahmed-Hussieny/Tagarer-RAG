"""Embeddings: generation (AI provider) + storage (pgvector via Postgres).

Generation supports Ollama (dev) and any OpenAI-compatible endpoint (prod)
via the AI_PROVIDER switch. Storage lives in the `document_chunks` table
(vector column + tsvector FTS index) — no separate vector DB.
"""

from __future__ import annotations

import asyncio
import logging
import uuid

import httpx
import sqlalchemy as sa
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.database import async_session
from app.core.nlp import EMBEDDING_MODEL, count_tokens

logger = logging.getLogger(__name__)

_OLLAMA_BASE_URL = settings.OLLAMA_BASE_URL


def _is_openai() -> bool:
    return settings.AI_PROVIDER == "openai"


def _embed_openai(texts: list[str]) -> list[list[float]]:
    """Embed via an OpenAI-compatible /embeddings endpoint (production)."""
    url = f"{settings.OPENAI_BASE_URL.rstrip('/')}/embeddings"
    payload = {"model": settings.OPENAI_EMBEDDING_MODEL, "input": texts}
    headers = {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"}
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
    return [item["embedding"] for item in data["data"]]


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((httpx.RequestError, httpx.TimeoutException, httpx.HTTPStatusError)),
)
def generate_embedding(text: str) -> list[float]:
    """Generate embedding vector for a single text string."""
    if _is_openai():
        return _embed_openai([text])[0]
    url = f"{_OLLAMA_BASE_URL.rstrip('/')}/api/embed"
    payload = {"model": EMBEDDING_MODEL, "input": text}
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
        return resp.json()["embeddings"][0]
    except httpx.RequestError as exc:
        logger.warning("Embedding provider connection error: %s", exc)
        raise


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    retry=retry_if_exception_type((httpx.RequestError, httpx.TimeoutException, httpx.HTTPStatusError)),
)
def _embed_batch(texts: list[str]) -> list[list[float]]:
    """Internal: embed a batch of texts."""
    if _is_openai():
        return _embed_openai(texts)
    url = f"{_OLLAMA_BASE_URL.rstrip('/')}/api/embed"
    payload = {"model": EMBEDDING_MODEL, "input": texts}
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
        return resp.json()["embeddings"]
    except httpx.RequestError as exc:
        logger.warning("Embedding batch connection error: %s", exc)
        raise


MAX_BATCH_SIZE = 256


def generate_embeddings_batch(texts: list[str], batch_size: int = MAX_BATCH_SIZE) -> list[list[float]]:
    """Generate embeddings for a list of texts in batches."""
    if not texts:
        return []
    results: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        results.extend(_embed_batch(texts[i : i + batch_size]))
    return results


# ---------------------------------------------------------------------------
# pgvector storage (replaces Qdrant upsert/delete)
# ---------------------------------------------------------------------------


async def upsert_embeddings(
    document_id: str,
    chunks: list[str],
    embeddings: list[list[float]],
    metadata: dict | None = None,
    language: str | None = None,
) -> int:
    """Store chunk embeddings in the document_chunks table (pgvector)."""
    if not chunks:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError(f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) length mismatch")

    meta = metadata or {}
    lang = language or meta.get("language", "")

    # Entity extraction and token counting are CPU-bound: keep them off the loop.
    rows = await asyncio.to_thread(_chunk_rows, chunks, embeddings, lang)

    async with async_session() as session:
        # Replace any prior chunks (idempotent re-index)
        await session.execute(
            sa.text("DELETE FROM document_chunks WHERE document_id = :doc_id"),
            {"doc_id": document_id},
        )
        for i, row in enumerate(rows):
            await session.execute(
                sa.text(
                    "INSERT INTO document_chunks "
                    "(id, document_id, chunk_index, text, language, entities, "
                    "token_count, embedding) "
                    "VALUES (:id, :doc_id, :idx, :text, :lang, :entities, "
                    ":tokens, CAST(:embedding AS vector))"
                ),
                {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}::{i}")),
                    "doc_id": document_id,
                    "idx": i,
                    **row,
                },
            )
        await session.commit()
    return len(chunks)


def _chunk_rows(chunks: list[str], embeddings: list[list[float]], lang: str) -> list[dict]:
    from app.core.entities import extract_entity_set

    return [
        {
            "text": chunk,
            "lang": lang,
            "entities": ",".join(extract_entity_set(chunk)),
            "tokens": count_tokens(chunk),
            "embedding": str(vector),
        }
        for chunk, vector in zip(chunks, embeddings, strict=False)
    ]
