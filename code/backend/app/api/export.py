"""BI export API.

Insight export (CSV and Excel) from extracted numeric data, and a standardized
export schema for Power BI, Tableau and CSV ingestion: a paginated JSON and CSV
query export with a fixed column schema, a Tableau Web Data Connector page, and
chart specifications. Access uses the same JWT authentication as other endpoints.
"""

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ClaimsUser, get_current_user
from app.core.database import get_db
from app.core.insights import build_chart_spec, export_csv, export_xlsx, extract_numeric_stats
from app.core.rate_limiter import limiter
from app.models.document import Document
from app.models.query import Query as QueryModel

router = APIRouter(prefix="/export", tags=["export"])


# ---------------------------------------------------------------------------
# Standardized export schema — Power BI / Tableau / CSV
# ---------------------------------------------------------------------------


def _query_rows(rows) -> list[dict]:
    return [
        {
            "query_id": q.id,
            "user_id": q.user_id,
            "query_text": q.query_text,
            "language": q.query_language,
            "confidence": q.confidence_score,
            "latency_ms": q.latency_ms,
            "tokens_used": q.tokens_used,
            "cost": q.cost,
            "model_used": q.model_used,
            "cache_hit": q.cache_hit,
            "created_at": q.created_at.isoformat() if q.created_at else None,
        }
        for q in rows
    ]


@router.get("/queries.csv", summary="Export query history as CSV")
@limiter.limit("30/minute")
async def export_queries_csv(
    request: Request,
    limit: int = Query(1000, ge=1, le=10000),
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rows = (
        (
            await db.execute(
                select(QueryModel)
                .where(QueryModel.user_id == current_user.id)
                .order_by(QueryModel.created_at.desc())
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )
    data = _query_rows(rows)
    columns = [
        "query_id",
        "user_id",
        "query_text",
        "language",
        "confidence",
        "latency_ms",
        "tokens_used",
        "cost",
        "model_used",
        "cache_hit",
        "created_at",
    ]
    csv_text = export_csv(data, columns)
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=queries.csv"},
    )


@router.get("/queries.json", summary="Export query history as paginated JSON (Power BI connector)")
@limiter.limit("30/minute")
async def export_queries_json(
    request: Request,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rows = (
        (
            await db.execute(
                select(QueryModel)
                .where(QueryModel.user_id == current_user.id)
                .order_by(QueryModel.created_at.desc())
                .offset(skip)
                .limit(limit)
            )
        )
        .scalars()
        .all()
    )
    return {"schema_version": "1.0", "count": len(rows), "skip": skip, "limit": limit, "rows": _query_rows(rows)}


@router.get("/tableau.wdc", summary="Tableau Web Data Connector")
@limiter.limit("30/minute")
async def tableau_wdc(
    request: Request,
    current_user: ClaimsUser = Depends(get_current_user),
):
    """A minimal Tableau WDC that pulls from the JSON export endpoint."""
    js = """// Tagarer Tableau Web Data Connector
(function () {
  var connector = tableau.makeConnector();
  connector.getSchema = function (schemaCallback) {
    var cols = [
      { id: "query_text", dataType: "string" },
      { id: "language", dataType: "string" },
      { id: "confidence", dataType: "float" },
      { id: "latency_ms", dataType: "int" },
      { id: "cost", dataType: "float" },
      { id: "cache_hit", dataType: "bool" },
      { id: "created_at", dataType: "datetime" }
    ];
    schemaCallback([{ id: "tagarer_queries", alias: "Tagarer Queries", columns: cols }]);
  };
  connector.getData = function (table, doneCallback) {
    fetch("/api/v1/export/queries.json?limit=1000", { headers: { "Authorization": "Bearer " + tableau.connectionData }})
      .then(r => r.json())
      .then(data => {
        table.appendRows(data.rows);
        doneCallback();
      }).catch(e => { doneCallback(); });
  };
  tableau.registerConnector(connector);
  tableau.submit();
})();
"""
    return Response(
        content=js,
        media_type="application/javascript",
        headers={"Content-Disposition": "attachment; filename=tagarer.wdc.js"},
    )


# ---------------------------------------------------------------------------
# Insight export
# ---------------------------------------------------------------------------

# NOTE: the .csv / .xlsx routes MUST be registered before the bare
# /insights/{document_id} route — Starlette matches routes in order, so
# otherwise "{document_id}" would greedily swallow the ".csv" suffix
# and these two routes would never match (404 on every export).


@router.get("/insights/{document_id}.csv", summary="Download insights as CSV")
@limiter.limit("30/minute")
async def insights_csv(
    request: Request,
    document_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    doc = (
        await db.execute(select(Document).where(Document.id == document_id, Document.user_id == current_user.id))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    from app.core.storage import read_document_text

    text = await asyncio.to_thread(read_document_text, doc.s3_key, doc.filename) or ""
    stats = extract_numeric_stats(text)
    rows = (
        [{"metric": "money", "value": v} for v in stats["money"]]
        + [{"metric": "percent", "value": v} for v in stats["percent"]]
        + [{"metric": "number", "value": v} for v in stats["numbers"]]
    )
    csv_text = export_csv(rows, ["metric", "value"])
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={document_id}_insights.csv"},
    )


@router.get("/insights/{document_id}.xlsx", summary="Download insights as Excel")
@limiter.limit("30/minute")
async def insights_xlsx(
    request: Request,
    document_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    doc = (
        await db.execute(select(Document).where(Document.id == document_id, Document.user_id == current_user.id))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    from app.core.storage import read_document_text

    text = await asyncio.to_thread(read_document_text, doc.s3_key, doc.filename) or ""
    stats = extract_numeric_stats(text)
    rows = (
        [{"metric": "money", "value": v} for v in stats["money"]]
        + [{"metric": "percent", "value": v} for v in stats["percent"]]
        + [{"metric": "number", "value": v} for v in stats["numbers"]]
    )
    content = export_xlsx(rows)
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f"attachment; filename={document_id}_insights.xlsx"},
    )


@router.get("/insights/{document_id}", summary="Extracted numeric insights + chart spec")
@limiter.limit("30/minute")
async def insights(
    request: Request,
    document_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    doc = (
        await db.execute(select(Document).where(Document.id == document_id, Document.user_id == current_user.id))
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    from app.core.storage import read_document_text

    text = ""
    try:
        text = await asyncio.to_thread(read_document_text, doc.s3_key, doc.filename) or ""
    except Exception:
        text = ""
    stats = extract_numeric_stats(text)
    chart = build_chart_spec(text)
    return {"document_id": document_id, "stats": stats, "chart": chart}
