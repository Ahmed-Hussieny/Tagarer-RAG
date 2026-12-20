"""User profile and history endpoints."""

from datetime import UTC, datetime, timedelta
from typing import cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.rate_limiter import limiter
from app.models.document import Document
from app.models.query import Query as QueryModel
from app.api.deps import ClaimsUser, get_current_user
from app.schemas.document import DocumentResponse
from app.schemas.query import QueryResponse

router = APIRouter(prefix="/users", tags=["users"])


async def shared_dashboard(db: AsyncSession, user: ClaimsUser, skip: int, limit: int, search: str):
    """Return shared metadata and aggregate usage only. Private documents stay out."""
    if not user.is_admin:
        raise HTTPException(403, "Administrator required")
    shared = Document.is_shared.is_(True)
    counts = dict((await db.execute(
        select(Document.status, func.count()).where(shared).group_by(Document.status)
    )).all())
    filters = [shared]
    if search.strip():
        filters.append(Document.original_filename.icontains(search.strip(), autoescape=True))
    total = await db.scalar(select(func.count()).select_from(Document).where(*filters))
    rows = (await db.execute(
        select(Document.id, Document.original_filename, Document.page_count, Document.status,
               Document.created_at, (Document.user_id == user.id).label("owned"))
        .where(*filters).order_by(Document.created_at.desc(), Document.id)
        .offset(skip).limit(limit)
    )).mappings().all()
    since = datetime.now(UTC) - timedelta(hours=24)
    queries, credits = (await db.execute(
        select(func.count(), func.coalesce(func.sum(QueryModel.cost), 0))
        .where(QueryModel.created_at >= since)
    )).one()
    return {
        "dashboard": True, "total": total, "skip": skip, "limit": limit,
        "shared": sum(counts.values()), "indexed": counts.get("indexed", 0),
        "pending": counts.get("processing", 0) + counts.get("pending", 0),
        "failed": counts.get("failed", 0), "queries": queries, "credits": credits,
        "items": [dict(row) for row in rows],
    }


@router.get(
    "/me/documents",
    response_model=dict,
    summary="List my documents",
    description="Returns a paginated list of documents owned by the current user.",
)
@limiter.limit("30/minute")
async def list_my_documents(
    request: Request,
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(20, ge=1, le=100, description="Page size"),
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if request.query_params.get("view") == "shared-dashboard":
        search = request.query_params.get("q", "")
        if len(search) > 160:
            raise HTTPException(400, "Search too long")
        return await shared_dashboard(db, current_user, skip, limit, search)
    # Total count
    count_q = select(func.count()).select_from(Document).where(Document.user_id == current_user.id)
    total = await db.scalar(count_q)

    # Paginated results
    q = (
        select(Document)
        .where(Document.user_id == current_user.id)
        .order_by(Document.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    result = await db.execute(q)
    docs = result.scalars().all()

    items = [
        DocumentResponse(
            id=d.id,
            filename=d.filename,
            original_filename=d.original_filename,
            file_type=d.file_type,
            file_size=d.file_size,
            status=d.status.value if hasattr(d.status, "value") else str(d.status),
            chunk_count=d.chunk_count,
            page_count=d.page_count,
            summary=d.summary,
            language=d.language,
            created_at=d.created_at,
        )
        for d in docs
    ]

    return {"items": items, "total": total, "skip": skip, "limit": limit}


@router.get(
    "/me/documents/{document_id}",
    response_model=DocumentResponse,
    summary="Get document detail",
    description="Returns a single document by ID, scoped to the current user.",
)
@limiter.limit("30/minute")
async def get_my_document(
    request: Request,
    document_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == current_user.id,
        )
    )
    doc = result.scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    return DocumentResponse(
        id=doc.id,
        filename=doc.filename,
        original_filename=doc.original_filename,
        file_type=doc.file_type,
        file_size=doc.file_size,
        status=doc.status.value if hasattr(doc.status, "value") else str(doc.status),
        chunk_count=doc.chunk_count,
        page_count=doc.page_count,
        summary=doc.summary,
        language=doc.language,
        created_at=doc.created_at,
    )


@router.get(
    "/me/analytics",
    response_model=dict,
    summary="Query analytics",
    description="Aggregated query stats for the current user: queries per day (7d), cache hit rate, avg latency, avg confidence.",
)
@limiter.limit("30/minute")
async def get_my_analytics(
    request: Request,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return lightweight analytics for the current user."""
    from datetime import datetime, timedelta

    now = datetime.now(UTC)
    week_ago = now - timedelta(days=7)

    # Queries per day (last 7 days)
    per_day_rows = await db.execute(
        select(
            func.date(QueryModel.created_at).label("day"),
            func.count(QueryModel.id).label("cnt"),
        )
        .where(
            QueryModel.user_id == current_user.id,
            QueryModel.created_at >= week_ago,
        )
        .group_by(func.date(QueryModel.created_at))
        .order_by(func.date(QueryModel.created_at))
    )
    per_day = {str(day): cnt for day, cnt in per_day_rows.all()}

    # Aggregates over all time
    agg = await db.execute(
        select(
            func.count(QueryModel.id),
            func.avg(QueryModel.latency_ms),
            func.avg(QueryModel.confidence_score),
            func.sum(QueryModel.cost),
        ).where(QueryModel.user_id == current_user.id)
    )
    total, avg_latency, avg_confidence, total_cost = cast(
        tuple[int, float | None, float | None, float | None], agg.one()
    )

    cache_hit_rows = await db.execute(
        select(func.count(QueryModel.id)).where(
            QueryModel.user_id == current_user.id,
            QueryModel.cache_hit.is_(True),
        )
    )
    cache_hits = cache_hit_rows.scalar() or 0

    return {
        "total_queries": total or 0,
        "queries_per_day": per_day,
        "cache_hit_rate": round(cache_hits / total, 3) if total else 0.0,
        "avg_latency_ms": round(avg_latency, 0) if avg_latency else None,
        "avg_confidence": round(avg_confidence, 3) if avg_confidence else None,
        "total_cost": round(total_cost or 0.0, 2),
    }


@router.get(
    "/me/queries",
    response_model=dict,
    summary="List my query history",
    description="Returns a paginated list of the current user's query history.",
)
@limiter.limit("30/minute")
async def list_my_queries(
    request: Request,
    skip: int = Query(0, ge=0, description="Number of records to skip"),
    limit: int = Query(20, ge=1, le=100, description="Page size"),
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    # Total count
    count_q = select(func.count()).select_from(QueryModel).where(QueryModel.user_id == current_user.id)
    total = await db.scalar(count_q)

    # Paginated results
    q = (
        select(QueryModel)
        .where(QueryModel.user_id == current_user.id)
        .order_by(QueryModel.created_at.desc())
        .offset(skip)
        .limit(limit)
    )
    result = await db.execute(q)
    queries = result.scalars().all()

    items = [
        QueryResponse(
            id=query.id,
            query_text=query.query_text,
            response_text=query.response_text,
            language=query.query_language or "en",
            tokens_used=query.tokens_used,
            credit_cost=query.cost,
            created_at=query.created_at,
        )
        for query in queries
    ]

    return {"items": items, "total": total, "skip": skip, "limit": limit}
