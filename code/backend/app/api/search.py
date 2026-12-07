"""Search API endpoint — wire up to retrieval/search_documents and hybrid_search."""

import time

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ClaimsUser, get_current_user
from app.core.config import settings
from app.core.credit_usage import deduct_query_credits
from app.core.database import get_db
from app.core.query_log import log_query
from app.core.rag import generate_snippet
from app.core.rate_limiter import limiter
from app.core.retrieval import hybrid_search, search_documents

router = APIRouter(prefix="/search", tags=["search"])


class SearchResult(BaseModel):
    document_id: str
    chunk_index: int
    text: str
    score: float
    snippet: str
    language: str | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total: int
    mode: str
    credit_cost: float = 0.0
    balance_after: float = 0.0
    low_balance_warning: str | None = None


@router.get(
    "/",
    response_model=SearchResponse,
    summary="Search documents",
    description="Vector or hybrid search across indexed documents. Returns ranked chunks with snippets. Deducts credits per search. Rate limited to 30 requests per minute.",
    responses={
        402: {"description": "Insufficient credits or usage limit reached"},
    },
)
@limiter.limit("30/minute")
async def search(
    request: Request,
    q: str = Query(..., min_length=1, description="Search query"),
    top_k: int = Query(10, ge=1, le=50, description="Number of results"),
    lang: str = Query("auto", pattern="^(auto|ar|en)$", description="Language filter"),
    mode: str = Query("hybrid", pattern="^(simple|hybrid)$", description="Search mode"),
    entity: str | None = Query(None, description="Filter by entity value (e.g. email, date, money)"),
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Search documents using vector similarity or hybrid search.

    Returns ranked results with relevance snippets.
    Requires authentication. Rate limited to 30 requests per minute.
    """
    start = time.time()

    # 1. Run search first (no credit charge if it fails)
    try:
        if mode == "hybrid":
            results = await hybrid_search(query=q, top_k=top_k, lang=lang, entity=entity, user_id=current_user.id)
        else:
            results = await search_documents(query=q, top_k=top_k, lang=lang, entity=entity, user_id=current_user.id)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Search failed. Please try again later.",
        )

    # 2. Add snippets
    for res in results:
        res["snippet"] = generate_snippet(res.get("text", ""), q)

    # 2b. Adaptive ranking — boost docs the user has engaged with
    from app.core.interactions import rerank_for_user

    results = await rerank_for_user(db, current_user.id, results)

    # 3. Deduct credits after successful search
    description = f"Search: {q[:80]}..."
    success, error, meta = await deduct_query_credits(
        user_id=current_user.id,
        cost=settings.CREDIT_COST_PER_SEARCH,
        db=db,
        action="search",
        description=description,
    )
    if not success:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=error or "Insufficient credits",
        )

    # 4. Build response
    result_items = []
    for res in results:
        result_items.append(
            SearchResult(
                document_id=res.get("document_id", ""),
                chunk_index=res.get("chunk_index", 0),
                text=res.get("text", ""),
                score=res.get("score", 0.0),
                snippet=res.get("snippet", ""),
                language=res.get("language"),
            )
        )

    response = SearchResponse(
        query=q,
        results=result_items,
        total=len(result_items),
        mode=mode,
        credit_cost=settings.CREDIT_COST_PER_SEARCH,
        balance_after=meta.get("balance_after", 0.0),
    )
    if meta.get("warning"):
        response.low_balance_warning = meta["warning"]

    # 5. Log query for analytics (never blocks the request)
    await log_query(
        user_id=current_user.id,
        query_text=q,
        query_language="auto",
        response_text=None,
        sources=result_items[:10],
        confidence_score=None,
        latency_ms=int((time.time() - start) * 1000),
        cost=settings.CREDIT_COST_PER_SEARCH,
        model_used=None,
        cache_hit=False,
    )

    return response
