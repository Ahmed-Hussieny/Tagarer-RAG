"""Q&A API endpoint — wire up to RAG pipeline with credit deduction."""

import asyncio
import logging
import re
import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.chat import visible_sources
from app.api.deps import ClaimsUser, get_current_user
from app.core.config import settings
from app.core import build_info
from app.core.credit_usage import charge_answer, deduct_query_credits, precheck_query_credits
from app.core.database import get_db
from app.core.embeddings import generate_embedding
from app.core.llm import LLMBusyError
from app.core.query_log import log_query
from app.core.indicators import plan
from app.core.table_research import table_request
from app.core.comparison import comparison_request
from app.core.rag import compute_confidence, rag_query
from app.core.rate_limiter import limiter
from app.core.page_evidence import enabled as page_evidence_enabled
from app.core.page_index import enabled as page_index_enabled
from app.core.semantic_cache import get_cached, set_cached

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/qa", tags=["qa"])


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2000)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    top_k: int = Field(10, ge=1, le=50, description="Number of context chunks")
    lang: str = Field("auto", description="Language: auto, ar, en")
    history: list[HistoryMessage] | None = Field(
        None, max_length=20, description="Conversation history as [{role, content}, ...]"
    )
    use_hybrid: bool = Field(True, description="Use hybrid search with query expansion")
    use_hyde: bool = Field(False, description="HyDE query expansion (extra LLM call, better recall)")
    model: str | None = Field(None, description="Ollama model name (None = auto-route by query complexity)")


class AskResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    all_contexts: list[dict[str, Any]]
    model: str | None
    language: str
    usage: dict[str, int]
    credit_cost: float = 0.0
    balance_after: float = 0.0
    low_balance_warning: str | None = None
    confidence: float | None = None
    cache_hit: bool = False


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question",
    description="Execute the full RAG pipeline: language detection, vector/hybrid search, context assembly, LLM generation with citations. Deducts credits per query. Rate limited to 10 requests per minute.",
    responses={
        402: {"description": "Insufficient credits or usage limit reached"},
        502: {"description": "Q&A pipeline failed (nothing charged)"},
        503: {"description": "LLM busy; retry after the Retry-After header"},
    },
)
@limiter.limit("10/minute")
async def ask(
    request: Request,
    body: AskRequest,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Ask a question and get an answer with cited sources.

    Executes the full RAG pipeline:
      1. Language detection
      2. Vector/hybrid search
      3. Context assembly
      4. LLM generation with grounded prompt
      5. Citation extraction
      6. Credit deduction (charged on success)

    Requires authentication. Rate limited to 10 requests per minute.
    """
    start = time.time()

    denied = await precheck_query_credits(current_user.id, settings.CREDIT_COST_PER_QUERY, db)
    if denied:  # before any paid call, as in the chat route
        raise HTTPException(status_code=status.HTTP_402_PAYMENT_REQUIRED, detail=denied)

    # 0. Semantic cache lookup (skips RAG + LLM entirely on hit). Follow-up
    # questions depend on the conversation, so they are never cached.
    cache_hit = False
    # Params must match exactly. The digit tokens stop near-duplicate questions that differ
    # only in a number ("Q1 2026" vs "Q3 2026" embed almost identically) from replaying answers.
    cache_params = {
        "evidence_version": 6 if page_index_enabled() else 5 if body.use_hybrid and page_evidence_enabled() else 4,
        # Answers of another build were checked by other rules, so they are never replayed.
        "build": build_info.code(),
        "numbers": re.findall(r"\d+", body.query),
        "lang": body.lang,
        "top_k": body.top_k,
        "model": body.model,
        "use_hybrid": body.use_hybrid,
        "use_hyde": body.use_hyde,
        "user_id": current_user.id,
    }
    use_cache = not body.history and not comparison_request(body.query) and not plan(body.query) and not table_request(body.query)
    query_embedding, cached = None, None
    if use_cache:
        try:
            # Blocking httpx call — keep it off the event loop (PERF-BLOCK-001).
            query_embedding = await asyncio.to_thread(generate_embedding, body.query)
            cached = get_cached(query_embedding, cache_params)
        except Exception:
            query_embedding, cached = None, None
    # A file deleted or a report withdrawn since then must not be quoted from an old answer.
    if cached and len(await visible_sources(cached.get("sources") or [], current_user.id, db)) < len(cached.get("sources") or []):
        cached = None

    if cached:
        cache_hit = True
        result = cached
    else:
        # 1. Run RAG pipeline first (no credit charge if it fails)
        try:
            result = await rag_query(
                query=body.query,
                top_k=body.top_k,
                lang=body.lang,
                history=[m.model_dump() for m in body.history] if body.history else None,
                use_hybrid=body.use_hybrid,
                use_hyde=body.use_hyde,
                model=body.model,
                user_id=current_user.id,
            )
        except LLMBusyError:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The model is busy. Please retry shortly.",
                headers={"Retry-After": "5"},
            )
        except Exception:
            logger.exception("Q&A pipeline failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Q&A pipeline failed. Please try again later.",
            )

    # 2. Deduct credits after successful RAG (deduction commits itself)
    description = f"Q&A query: {body.query[:80]}..."
    cost, success, error, meta = await charge_answer(
        result,
        current_user.id,
        settings.CREDIT_COST_PER_QUERY,
        db,
        charge=deduct_query_credits,
        action="qa",
        description=description,
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=error or "Insufficient credits",
        )

    # 3. Augment response with credit + confidence info
    result["credit_cost"] = cost
    result["balance_after"] = meta.get("balance_after", 0.0)
    result["cache_hit"] = cache_hit
    if meta.get("warning"):
        result["low_balance_warning"] = meta["warning"]
    if not cache_hit:
        result["confidence"] = compute_confidence(result.get("sources") or [])
        # Never cache an answer without evidence: it would be served to every similar query.
        if use_cache and query_embedding and result.get("sources"):
            set_cached(query_embedding, body.query, result, cache_params)
    else:
        result.setdefault("confidence", None)

    # 4. Log query for analytics (never blocks the request)
    await log_query(
        user_id=current_user.id,
        query_text=body.query,
        query_language=result.get("language", "en"),
        response_text=result.get("answer"),
        sources=result.get("sources"),
        confidence_score=result.get("confidence"),
        latency_ms=int((time.time() - start) * 1000),
        tokens_used=result.get("usage", {}).get("total_tokens"),
        cost=cost,
        model_used=result.get("model"),
        cache_hit=cache_hit,
    )

    return AskResponse(**result)
