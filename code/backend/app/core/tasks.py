"""Background document indexing — FastAPI BackgroundTasks.

Celery removed: indexing is download -> parse -> chunk -> embed -> store,
which is short-lived at this service's scale. BackgroundTasks covers it;
add ARQ when indexing volume justifies a broker + worker process.
"""

from __future__ import annotations

import asyncio
import logging

from sqlalchemy import text as sql_text

from app.core.database import async_session
from app.core.document_parser import parse_from_bytes
from app.core.embeddings import generate_embeddings_batch, upsert_embeddings
from app.core.llm import LLMBusyError
from app.core.metrics import DOCUMENTS_INDEXED
from app.core.nlp import chunk_text, detect_language
from app.core.rag import _summarize_chunk_batches
from app.core.storage import read_file_bytes

logger = logging.getLogger(__name__)

# Keep database-heavy indexing work bounded so the API and chat retain
# PostgreSQL connections during bulk uploads.
_indexing_gate = asyncio.Semaphore(2)

# Indexing summaries take at most one LLM slot at a time (PERF-QUEUE-001).
_summary_gate = asyncio.Semaphore(1)


# Columns the indexing pipeline may write. The SET clause is built by string
# concatenation, so the key set is validated against this whitelist.
_ALLOWED_DOC_FIELDS = {"status", "chunk_count", "page_count", "summary", "language"}


async def _update_document(document_id: str, **fields) -> None:
    """Update document row (status/chunk_count/language/summary)."""
    if not fields:
        return
    unknown = set(fields) - _ALLOWED_DOC_FIELDS
    if unknown:
        raise ValueError(f"Unsupported document fields: {sorted(unknown)}")
    fields["updated_at"] = "NOW()"
    sets = ", ".join(f"{key} = 'NOW()'::timestamptz" if key == "updated_at" else f"{key} = :{key}" for key in fields)
    fields.pop("updated_at")
    async with async_session() as session:
        await session.execute(
            sql_text(f"UPDATE documents SET {sets} WHERE id = :doc_id"),
            {**fields, "doc_id": document_id},
        )
        await session.commit()


def _parse_and_chunk(file_bytes: bytes, filename: str):
    """CPU-bound parse/chunk/detect; runs off the event loop via to_thread."""
    from collections import Counter

    parsed = parse_from_bytes(file_bytes, filename)
    lang = detect_language(parsed.text)
    chunks = chunk_text(parsed.text, chunk_size=512, overlap=64)
    # Use most common per-chunk language as primary
    chunk_languages = [detect_language(c) for c in chunks]
    primary_lang = Counter(chunk_languages).most_common(1)[0][0] if chunk_languages else lang
    return parsed, lang, chunks, primary_lang


async def index_pipeline(document_id: str, s3_key: str, filename: str, summarize: bool = True) -> dict:
    """Full indexing pipeline: download -> parse -> chunk -> embed -> store."""
    file_bytes = await asyncio.to_thread(read_file_bytes, s3_key)
    parsed, lang, chunks, primary_lang = await asyncio.to_thread(_parse_and_chunk, file_bytes, filename)
    embeddings = await asyncio.to_thread(generate_embeddings_batch, chunks)

    await upsert_embeddings(
        document_id,
        chunks,
        embeddings,
        metadata={"language": primary_lang},
    )

    # Summarize (best-effort, never fails indexing)
    summary = ""
    if summarize:
        try:
            async with _summary_gate:
                summary = await _summarize_chunk_batches(
                    [
                        {"chunk_index": index, "text": chunk}
                        for index, chunk in enumerate(chunks)
                    ],
                    model=None,
                )
        except LLMBusyError:
            logger.warning("Summary skipped for doc %s: LLM busy, stored without summary", document_id)
            summary = ""
        except Exception:
            summary = ""

    await _update_document(
        document_id,
        status="indexed",
        chunk_count=len(chunks),
        language=lang,
    )
    if summary:
        await _update_document(document_id, summary=summary)

    DOCUMENTS_INDEXED.labels(status="success").inc()
    return {"document_id": document_id, "status": "indexed"}


async def index_document(document_id: str, s3_key: str, filename: str) -> dict:
    """BackgroundTasks entry point with failure status recording."""
    async with _indexing_gate:
        try:
            return await index_pipeline(document_id, s3_key, filename)
        except Exception as exc:
            logger.error("Indexing failed for doc %s: %s", document_id, exc)
            DOCUMENTS_INDEXED.labels(status="failed").inc()
            try:
                await _update_document(document_id, status="failed")
            except Exception:
                logger.exception("Could not mark doc %s as failed", document_id)
            return {"document_id": document_id, "status": "failed"}
