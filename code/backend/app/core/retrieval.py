"""Retrieval: vector (pgvector) + lexical (Postgres FTS) hybrid search.

Single Postgres round-trip per leg. The vector leg uses cosine distance on
the `document_chunks.embedding` column (HNSW-indexed); the lexical leg uses
`ts_rank` over a `to_tsvector('simple', text)` GIN index. Results are fused
with Reciprocal Rank Fusion (RRF) — cross-encoder-free, calibration-free.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import defaultdict

import sqlalchemy as sa

from app.core.database import async_session
from app.core.embeddings import generate_embedding
from app.core.library_store import keywords
from app.core.report_library import END, PAGE
from app.core.metrics import (
    ERROR_COUNTER,
    VECTOR_SEARCH_DURATION,
    VECTOR_SEARCH_REQUESTS,
)

logger = logging.getLogger(__name__)

RRF_K = 60  # standard RRF constant


def _title_from_text(text: str | None) -> str:
    """Extract a real heading, including the Name field in OCR metadata blocks."""
    if not isinstance(text, str):
        return ""

    lines = text.splitlines()
    # OCR corpus files start with a generated metadata block. Its `Name:` value
    # is the catalog title; the block label itself is never the document title.
    for line in lines:
        if line.strip().startswith("<<<PAGE"):
            break
        match = re.match(r"^\s*(?:name|title|document title)\s*[:：]\s*(.+?)\s*$", line, re.IGNORECASE)
        if match:
            title = match.group(1).strip()
            if title:
                return title[:157].rsplit(" ", 1)[0].rstrip(" ,;:.-") + "…" if len(title) > 160 else title

    boilerplate = ("document metadata", "classification:", "url:", "pdfname:", "year:", "<<<page")
    for line in lines:
        title = line.strip().lstrip("#*-• ").strip()
        if not title or title.startswith(("---", "___", "===")) or title.casefold().startswith(boilerplate):
            continue
        if len(title) > 160:
            title = title[:157].rsplit(" ", 1)[0].rstrip(" ,;:.-") + "…"
        return title
    return ""


def _result_row_to_dict(row) -> dict:
    document_name = getattr(row, "document_name", "")
    if not isinstance(document_name, str) or not document_name.strip():
        document_name = getattr(row, "stored_filename", "")
    if not isinstance(document_name, str):
        document_name = ""
    document_title = _title_from_text(getattr(row, "title_text", None)) or _title_from_text(row.text)
    # A native chunk may span pages. Only attribute it when a single complete
    # OCR page is the entire passage. Chunk indices are never page numbers.
    start = PAGE.match(row.text.lstrip())
    page = None
    if start:
        block = row.text.lstrip()
        end = END.search(block, start.end())
        if end and start[1] == end[1] and not block[end.end():].strip() and not PAGE.search(block, start.end()):
            page = int(start[1])
    return {
        "text": row.text,
        **({"source_page": page} if page else {}),
        "document_id": row.document_id,
        "document_name": document_name,
        "document_title": document_title,
        "chunk_index": row.chunk_index,
        "score": float(row.score),
        "language": row.language or "",
        "token_count": row.token_count or 0,
    }


# Vowel marks and tatweel, removed before matching: يُوسُف is found by يوسف.
_MARKS = "".join(map(chr, [0x640, 0x670, *range(0x64B, 0x660)]))


def _like(term: str) -> str:
    """ILIKE pattern that ignores common Arabic spelling variants (قصه/قصة, احصاء/إحصاء)."""
    literal = re.sub(r"([\\%_])", r"\\\1", term)
    literal = re.sub("^([وفبك]?(?:ال|لل)?)[اأإآٱ](?!ل)", r"\1_", literal)
    return "%" + re.sub("[ةهىي]$", "_", literal) + "%"


async def find_own_documents(user_id: str | None, terms: list[str]) -> list[dict]:
    """The caller's private uploads, with how many of the terms each one mentions anywhere."""
    if not user_id:
        return []
    terms = terms[:8]
    params: dict[str, object] = {"user_id": user_id, "marks": _MARKS}
    params.update({f"term_{index}": _like(term) for index, term in enumerate(terms)})
    hits = " + ".join(
        f"COALESCE(MAX(CASE WHEN docs.original_filename ILIKE :term_{index} "
        f"OR translate(chunks.text, :marks, '') ILIKE :term_{index} THEN 1 ELSE 0 END), 0)"
        for index in range(len(terms))
    ) or "0"
    sql = sa.text(f"""
        SELECT docs.id, docs.original_filename AS document_name, docs.status::text AS status,
               docs.language, docs.created_at, ({hits}) AS hits,
               MAX(CASE WHEN chunks.chunk_index = 0 THEN chunks.text END) AS title_text
        FROM documents AS docs LEFT JOIN document_chunks AS chunks ON chunks.document_id = docs.id
        WHERE docs.user_id = :user_id AND docs.is_shared IS NOT TRUE
        GROUP BY docs.id, docs.original_filename, docs.status, docs.language, docs.created_at
        ORDER BY hits DESC, docs.created_at DESC LIMIT 20
    """)
    if not terms:
        params.pop("marks")
    async with async_session() as session:
        rows = (await session.execute(sql, params)).all()
    return [{"document_id": row.id, "document_name": row.document_name, "status": str(row.status).lower(),
             "document_title": _title_from_text(row.title_text) or row.document_name,
             "uploaded_at": row.created_at.isoformat() if row.created_at else "",
             "uploaded": row.created_at.strftime("%Y-%m-%d") if row.created_at else "",
             "language": row.language or "", "hits": int(row.hits)} for row in rows]


async def find_documents_by_title(query: str, user_id: str | None, limit: int = 20) -> list[dict]:
    """Find accessible indexed documents whose title contains query terms.

    Used when a user asks to summarize a named report. This title-oriented
    lookup avoids relying on semantic similarity to retrieve a few chunks.
    """
    terms = list(dict.fromkeys(re.findall(r"[\w\u0600-\u06ff]+", query.casefold())))
    stop_words = {
        "the", "annual", "report", "for", "from", "about", "please", "summarize", "summary",
        "التقرير", "تقرير", "السنوي", "سنوي", "ملخص", "لخص", "لي", "عن", "من", "في", "عام", "لعام",
    }
    terms = [term for term in terms if len(term) > 1 and term not in stop_words]
    if not terms:
        return []

    conditions = []
    ranking = []
    params: dict[str, object] = {"user_id": user_id, "limit": limit}
    for index, term in enumerate(terms[:12]):
        key = f"term_{index}"
        params[key] = _like(term)
        conditions.append(
            f"(docs.original_filename ILIKE :{key} OR docs.filename ILIKE :{key} "
            f"OR COALESCE(docs.summary, '') ILIKE :{key} OR EXISTS ("
            f"SELECT 1 FROM document_chunks title_chunk WHERE title_chunk.document_id = docs.id "
            f"AND title_chunk.chunk_index = 0 AND title_chunk.text ILIKE :{key}))"
        )
        ranking.append(
            f"CASE WHEN docs.original_filename ILIKE :{key} OR docs.filename ILIKE :{key} "
            f"OR EXISTS (SELECT 1 FROM document_chunks title_chunk WHERE title_chunk.document_id = docs.id "
            f"AND title_chunk.chunk_index = 0 AND title_chunk.text ILIKE :{key}) THEN 1 ELSE 0 END"
        )

    sql = sa.text(
        f"""
        SELECT docs.id, docs.original_filename AS document_name,
               docs.filename AS stored_filename, docs.summary,
               first_chunk.text AS title_text,
               docs.chunk_count, docs.language
        FROM documents AS docs
        LEFT JOIN LATERAL (
            SELECT title_chunk.text FROM document_chunks AS title_chunk
            WHERE title_chunk.document_id = docs.id AND title_chunk.chunk_index = 0 LIMIT 1
        ) AS first_chunk ON TRUE
        WHERE docs.status = 'indexed'
          AND (docs.is_shared IS TRUE OR docs.user_id = :user_id)
          AND ({' OR '.join(conditions)})
        ORDER BY ({' + '.join(ranking)}) DESC, docs.original_filename
        LIMIT :limit
        """
    )
    async with async_session() as session:
        rows = (await session.execute(sql, params)).all()
    return [
        {
            "document_id": row.id,
            "document_name": row.document_name or row.stored_filename,
            "stored_filename": row.stored_filename,
            "document_title": _title_from_text(row.title_text) or row.document_name or row.stored_filename,
            "summary": row.summary or "",
            "chunk_count": row.chunk_count or 0,
            "language": row.language or "",
        }
        for row in rows
    ]


async def list_shared_reports(offset: int = 0, limit: int = 25) -> tuple[list[dict], int]:
    """Return a stable page of indexed shared reports and the full catalog size."""
    sql = sa.text(
        """
        SELECT docs.id, docs.original_filename AS document_name,
               docs.filename AS stored_filename, docs.language,
               first_chunk.text AS title_text
        FROM documents AS docs
        LEFT JOIN LATERAL (
            SELECT title_chunk.text FROM document_chunks AS title_chunk
            WHERE title_chunk.document_id = docs.id AND title_chunk.chunk_index = 0 LIMIT 1
        ) AS first_chunk ON TRUE
        WHERE docs.status = 'indexed' AND docs.is_shared IS TRUE
        ORDER BY docs.original_filename, docs.id
        LIMIT :limit OFFSET :offset
        """
    )
    count_sql = sa.text(
        "SELECT COUNT(*) FROM documents WHERE status = 'indexed' AND is_shared IS TRUE"
    )
    async with async_session() as session:
        total = int((await session.execute(count_sql)).scalar_one())
        rows = (await session.execute(sql, {"limit": limit, "offset": offset})).all()
    reports = [
        {
            "document_id": row.id,
            "document_title": _title_from_text(row.title_text) or row.document_name or row.stored_filename,
            "document_name": row.document_name or row.stored_filename,
            "language": row.language or "",
        }
        for row in rows
    ]
    return reports, total


async def get_document_chunks(document_id: str, user_id: str | None) -> list[dict]:
    """Load every ordered chunk for an accessible document."""
    sql = sa.text(
        """
        SELECT chunks.document_id, docs.original_filename AS document_name,
               docs.filename AS stored_filename, chunks.chunk_index, chunks.text,
               chunks.language, chunks.token_count
        FROM document_chunks AS chunks
        JOIN documents AS docs ON docs.id = chunks.document_id
        WHERE docs.id = :document_id
          AND docs.status = 'indexed'
          AND (docs.is_shared IS TRUE OR docs.user_id = :user_id)
        ORDER BY chunks.chunk_index ASC
        """
    )
    async with async_session() as session:
        rows = (await session.execute(sql, {"document_id": document_id, "user_id": user_id})).all()
    doc_title = _title_from_text(rows[0].text) or rows[0].document_name or rows[0].stored_filename if rows else ""
    return [
        {
            "document_id": row.document_id,
            "document_name": row.document_name or row.stored_filename,
            "document_title": doc_title,
            "chunk_index": row.chunk_index,
            "text": row.text,
            "language": row.language or "",
            "token_count": row.token_count or 0,
            "score": 1.0,
            "retrieval_score": 1.0,
        }
        for row in rows
    ]


async def _summary_leg(query: str, top_k: int, user_id: str | None = None) -> list[dict]:
    """Find reports by their whole-document summaries for corpus-wide recall."""
    if not query:
        return []
    sql = sa.text(
        """
        SELECT docs.id AS document_id,
               ts_rank(docs.summary_tsv, websearch_to_tsquery('simple', :q)) AS score
        FROM documents AS docs
        WHERE docs.status = 'indexed'
          AND (docs.is_shared IS TRUE OR docs.user_id = :user_id)
          AND docs.summary_tsv @@ websearch_to_tsquery('simple', :q)
        ORDER BY score DESC, docs.id
        LIMIT :k
        """
    )
    try:
        async with async_session() as session:
            rows = (
                await session.execute(
                    sql,
                    {"q": query, "user_id": user_id, "k": top_k},
                )
            ).all()
        return [{"document_id": row.document_id, "score": float(row.score)} for row in rows]
    except Exception as exc:
        logger.warning("Report-summary search failed (continuing chunk search): %s", exc)
        return []


async def _vector_leg(
    query_vector: list[float],
    top_k: int,
    lang_filter: str | None,
    entity_filter: str | None,
    user_id: str | None = None,
    document_ids: list[str] | None = None,
) -> list[dict]:
    """KNN over document_chunks.embedding (cosine distance -> similarity)."""
    start = time.time()
    try:
        async with async_session() as session:
            sql = sa.text(
                """
                SELECT chunks.document_id, docs.original_filename AS document_name,
                       docs.filename AS stored_filename,
                       first_chunk.text AS title_text,
                       chunks.chunk_index, chunks.text, chunks.language, chunks.token_count,
                       1 - (chunks.embedding <=> CAST(:vec AS vector)) AS score
                FROM document_chunks AS chunks
                JOIN documents AS docs ON docs.id = chunks.document_id
                LEFT JOIN LATERAL (
                    SELECT title_chunk.text
                    FROM document_chunks AS title_chunk
                    WHERE title_chunk.document_id = docs.id AND title_chunk.chunk_index = 0
                    LIMIT 1
                ) AS first_chunk ON TRUE
                WHERE (docs.is_shared IS TRUE OR docs.user_id = :user_id)
                  AND docs.status = 'indexed'
                  AND (CAST(:doc_ids AS text[]) IS NULL OR docs.id = ANY(CAST(:doc_ids AS text[])))
                  AND (CAST(:lang AS text) IS NULL OR chunks.language = :lang)
                  AND (CAST(:entity AS text) IS NULL OR chunks.entities LIKE :entity_like)
                ORDER BY embedding <=> CAST(:vec AS vector)
                LIMIT :k
                """
            )
            rows = (
                await session.execute(
                    sql,
                    {
                        "vec": str(query_vector),
                        "lang": lang_filter,
                        "entity": entity_filter,
                        "entity_like": f"%{entity_filter}%" if entity_filter else None,
                        "user_id": user_id,
                        "doc_ids": document_ids,
                        "k": top_k,
                    },
                )
            ).all()
        results = [_result_row_to_dict(r) for r in rows]
        VECTOR_SEARCH_DURATION.labels(search_type="vector").observe(time.time() - start)
        VECTOR_SEARCH_REQUESTS.labels(search_type="vector", status="success").inc()
        return results
    except Exception as exc:
        VECTOR_SEARCH_DURATION.labels(search_type="vector").observe(time.time() - start)
        VECTOR_SEARCH_REQUESTS.labels(search_type="vector", status="error").inc()
        ERROR_COUNTER.labels(endpoint="_vector_leg", error_type=type(exc).__name__).inc()
        logger.error("pgvector search failed: %s", exc, exc_info=True)
        raise


async def _own_documents(user_id: str | None) -> list[str]:
    if not user_id:
        return []
    async with async_session() as session:
        rows = (await session.execute(sa.text(
            "SELECT id FROM documents WHERE user_id = :user_id AND is_shared IS NOT TRUE AND status = 'indexed'"
        ), {"user_id": user_id})).all()
    return [row.id for row in rows]


async def _fts_leg(
    query: str,
    top_k: int,
    lang_filter: str | None,
    user_id: str | None = None,
    *,
    strict: bool = False,
    own_only: bool = False,
) -> list[dict]:
    """Lexical recall via Postgres full-text search with ts_rank scoring.

    own_only searches just the caller's private uploads. Ranking common words over the
    whole shared corpus reads most of the table (22-34 s on production), and the page
    index already covers that corpus.
    """
    start = time.time()
    try:
        own = await _own_documents(user_id) if own_only else []
        if own_only and not own:
            return []
        scope = "AND chunks.document_id = ANY(CAST(:doc_ids AS text[]))" if own_only else ""
        async with async_session() as session:
            sql = sa.text(
                f"""
                SELECT chunks.document_id, docs.original_filename AS document_name,
                       docs.filename AS stored_filename,
                       first_chunk.text AS title_text,
                       chunks.chunk_index, chunks.text, chunks.language, chunks.token_count,
                       ts_rank(text_tsv, websearch_to_tsquery('simple', :q)) AS score
                FROM document_chunks AS chunks
                JOIN documents AS docs ON docs.id = chunks.document_id
                LEFT JOIN LATERAL (
                    SELECT title_chunk.text
                    FROM document_chunks AS title_chunk
                    WHERE title_chunk.document_id = docs.id AND title_chunk.chunk_index = 0
                    LIMIT 1
                ) AS first_chunk ON TRUE
                WHERE (docs.is_shared IS TRUE OR docs.user_id = :user_id)
                  AND docs.status = 'indexed'
                  AND chunks.text_tsv @@ websearch_to_tsquery('simple', :q)
                  AND (CAST(:lang AS text) IS NULL OR chunks.language = :lang)
                  {scope}
                ORDER BY score DESC
                LIMIT :k
                """
            )
            rows = (
                await session.execute(
                    sql,
                    # websearch_to_tsquery never raises on raw user input (punctuation,
                    # quotes, operators); 'simple' matches the stored text_tsv column.
                    {"q": query, "lang": lang_filter, "user_id": user_id, "k": top_k,
                     **({"doc_ids": own} if own_only else {})},
                )
            ).all()
        results = [_result_row_to_dict(r) for r in rows]
        VECTOR_SEARCH_DURATION.labels(search_type="fts").observe(time.time() - start)
        VECTOR_SEARCH_REQUESTS.labels(search_type="fts", status="success").inc()
        return results
    except Exception as exc:
        VECTOR_SEARCH_DURATION.labels(search_type="fts").observe(time.time() - start)
        VECTOR_SEARCH_REQUESTS.labels(search_type="fts", status="error").inc()
        logger.warning("FTS leg failed (continuing vector-only): %s", exc)
        if strict:
            raise
        return []


async def _hybrid_fts(query, top_k, lang_filter, user_id, **scope):
    rows = await _fts_leg(query, top_k, lang_filter, user_id, strict=True, **scope)
    if rows:
        return rows
    # The simple configuration ANDs conversational words. On a miss, give the
    # index a bounded disjunction of normalized topic terms and token variants.
    terms = [term for term in keywords(query) if not term.isdigit()]
    if not terms or len(terms) == 1 and terms[0] == query:
        return []
    variants = []
    for term in terms[:6]:
        variants.append(term)
        if re.search(r"[ء-ي]", term):
            variants.append("ال" + term)
    alternative = " OR ".join(variants)
    return await _fts_leg(alternative, top_k, lang_filter, user_id, strict=True, **scope)


async def search_documents(
    query: str,
    top_k: int = 10,
    lang: str = "auto",
    entity: str | None = None,
    user_id: str | None = None,
) -> list[dict]:
    """Vector-only search across shared docs and the caller's private docs."""
    if not query:
        return []

    search_lang = None
    if lang in ("ar", "en"):
        search_lang = lang

    # generate_embedding is a blocking httpx call — off-load it or it stalls
    # the event loop for every concurrent request (PERF-BLOCK-001).
    query_vector = await asyncio.to_thread(generate_embedding, query)
    return await _vector_leg(
        query_vector=query_vector,
        top_k=top_k,
        lang_filter=search_lang,
        entity_filter=entity,
        user_id=user_id,
    )


async def hybrid_search(
    query: str,
    top_k: int = 10,
    lang: str = "auto",
    entity: str | None = None,
    user_id: str | None = None,
    *,
    shared_lexical: bool = True,
) -> list[dict]:
    """Real hybrid search: pgvector KNN + Postgres FTS, fused via RRF.

    The previous Qdrant-based hybrid never functioned (no sparse vector was
    configured and the FTS call passed raw text to query_points); this one
    actually runs both legs against Postgres.

    shared_lexical=False limits the text leg to private uploads, for callers that
    search the shared library through the page index. The vector leg is unchanged.
    """
    scope = {} if shared_lexical else {"own_only": True}
    start_time = time.time()

    if not query:
        return []

    search_lang = None
    if lang in ("ar", "en"):
        search_lang = lang

    # Arabic detection only drives the language filter now; Postgres 'simple'
    # config + multilingual embeddings handle cross-lingual recall.
    try:
        query_vector = await asyncio.to_thread(generate_embedding, query)
    except Exception as exc:
        logger.warning("Embedding unavailable for hybrid search (%s)", type(exc).__name__)
        rows = await _hybrid_fts(query, top_k, search_lang, user_id, **scope)
        peak = max((row["score"] for row in rows), default=0.0)
        return [{**row, "retrieval_score": row["score"] / peak if peak else 0.0} for row in rows]

    # Run both legs concurrently on separate connections
    vector_task = asyncio.create_task(_vector_leg(query_vector, top_k * 2, search_lang, entity, user_id))
    fts_task = asyncio.create_task(_hybrid_fts(query, top_k * 2, search_lang, user_id, **scope))
    summary_task = asyncio.create_task(_summary_leg(query, max(top_k, 8), user_id))
    # Summaries nominate reports; vector search then selects original source chunks.
    summary_candidates = await summary_task
    summary_vector_task = (
        asyncio.create_task(
            _vector_leg(
                query_vector,
                top_k,
                search_lang,
                entity,
                user_id,
                [item["document_id"] for item in summary_candidates],
            )
        )
        if summary_candidates
        else None
    )
    tasks = [vector_task, fts_task] + ([summary_vector_task] if summary_vector_task else [])
    # A failing leg degrades to the remaining search legs.
    results = await asyncio.gather(*tasks, return_exceptions=True)
    if all(isinstance(result, BaseException) for result in results):
        raise RuntimeError("Native retrieval indexes unavailable") from results[0]
    vector_results = results[0] if not isinstance(results[0], BaseException) else []
    fts_results = results[1] if not isinstance(results[1], BaseException) else []
    summary_vector_results = (
        results[2] if len(results) > 2 and not isinstance(results[2], BaseException) else []
    )
    if isinstance(results[0], BaseException):
        logger.error("Vector leg failed: %s", results[0])

    # Reciprocal Rank Fusion
    scores: dict[str, float] = defaultdict(float)
    results_map: dict[str, dict] = {}
    # Real similarity per chunk, kept separate from the fused RRF rank score so
    # downstream confidence stays a similarity signal, not a rank artifact.
    real_scores: dict[str, float] = {}
    # ts_rank is unbounded and not comparable to cosine, so normalize the
    # lexical leg against its own best hit.
    fts_top = max((r["score"] for r in fts_results), default=0.0)

    for pos, res in enumerate(fts_results):
        key = f"{res['document_id']}::{res['chunk_index']}"
        scores[key] += 1.0 / (RRF_K + pos)
        results_map.setdefault(key, res)
        real_scores.setdefault(key, (res["score"] / fts_top) if fts_top else 0.0)

    for pos, res in enumerate(vector_results):
        key = f"{res['document_id']}::{res['chunk_index']}"
        scores[key] += 1.0 / (RRF_K + pos)
        results_map.setdefault(key, res)
        real_scores[key] = res["score"]  # cosine similarity wins: calibrated 0..1

    summary_vector_top = max((r["score"] for r in summary_vector_results), default=0.0)
    for pos, res in enumerate(summary_vector_results):
        key = f"{res['document_id']}::{res['chunk_index']}"
        scores[key] += 1.0 / (RRF_K + pos)
        results_map.setdefault(key, res)
        real_scores.setdefault(key, (res["score"] / summary_vector_top) if summary_vector_top else 0.0)

    sorted_keys = sorted(scores, key=lambda k: scores[k], reverse=True)

    output = []
    for key in sorted_keys[:top_k]:
        result = results_map[key].copy()
        result["score"] = round(scores[key], 6)
        result["retrieval_score"] = round(real_scores.get(key, 0.0), 6)
        output.append(result)

    VECTOR_SEARCH_DURATION.labels(search_type="hybrid").observe(time.time() - start_time)
    VECTOR_SEARCH_REQUESTS.labels(search_type="hybrid", status="success").inc()
    return output
