"""Intelligence endpoints.

- GET  /intelligence/recommendations — personalized doc recommendations
- GET  /intelligence/trends          — sliding-window topic trends
- POST /intelligence/interactions    — log click/save/dwell events
- POST /intelligence/anomalies       — outlier + conflict detection across docs
"""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ClaimsUser, get_current_user
from app.core.anomaly import detect_anomalies, detect_conflicts
from app.core.database import get_db
from app.core.interactions import log_interaction
from app.core.rate_limiter import limiter
from app.core.recommendations import recommend_for_user
from app.core.trends import detect_trends
from app.models.document import Document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/intelligence", tags=["intelligence"])


class InteractionIn(BaseModel):
    document_id: str = Field(..., description="Document the user engaged with")
    event_type: str = Field(..., pattern="^(click|save|view|dwell)$", description="Event type")


class AnomalyRequest(BaseModel):
    values: list[float] | None = Field(None, description="Numeric series for outlier detection")
    documents: list[dict] | None = Field(None, description="[{document_id, metrics:{...}}] for conflict detection")


@router.get("/recommendations", summary="Personalized document recommendations")
@limiter.limit("30/minute")
async def recommendations(
    request: Request,
    top_k: int = 8,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Recommend documents based on the user's query history (content-based,
    with cold-start fallback to recent + globally popular documents)."""
    try:
        recs = await recommend_for_user(db, current_user.id, top_k=top_k)
    except Exception:
        logger.exception("Recommendations failed for user=%s", current_user.id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Recommendations unavailable")
    return {"recommendations": recs}


@router.get("/trends", summary="Query topic trends over sliding windows")
@limiter.limit("30/minute")
async def trends(
    request: Request,
    scope: str = "user",
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Detect emerging topics (20%+ frequency change in 7 days) and drift.

    M2: defaults to the caller's own queries; the global (all-users) view is admin-only.
    """
    if scope == "global" and not current_user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Global trends require admin role")
    user_id = None if scope == "global" else current_user.id
    try:
        result = await detect_trends(db, user_id=user_id)
    except Exception:
        logger.exception("Trends failed for user=%s scope=%s", current_user.id, scope)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Trends unavailable")
    return result


@router.post("/interactions", summary="Log a user interaction event", status_code=status.HTTP_201_CREATED)
@limiter.limit("60/minute")
async def interactions(
    request: Request,
    payload: InteractionIn,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Record click/save/view/dwell so future searches can be reranked for the user."""
    exists = (await db.execute(
        select(Document.id).where(
            Document.id == payload.document_id,
            (Document.is_shared.is_(True)) | (Document.user_id == current_user.id),
        )
    )).scalar_one_or_none()
    if exists is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    ok = await log_interaction(
        db,
        user_id=current_user.id,
        document_id=payload.document_id,
        event_type=payload.event_type,
    )
    if not ok:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed to log interaction")
    return {"status": "logged", "event_type": payload.event_type, "document_id": payload.document_id}


@router.post("/anomalies", summary="Outlier + cross-document conflict detection")
@limiter.limit("30/minute")
async def anomalies(
    request: Request,
    payload: AnomalyRequest,
    current_user: ClaimsUser = Depends(get_current_user),
):
    """Detect outliers in a numeric series (IQR + Z-score) and conflicting
    numeric claims across documents (>25% divergence)."""
    result: dict[str, object] = {"user_id": current_user.id}
    if payload.values:
        result["anomalies"] = detect_anomalies(payload.values)
    if payload.documents:
        result["conflicts"] = detect_conflicts(payload.documents)
    if not payload.values and not payload.documents:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Provide values and/or documents")
    return result
