"""Team collaboration API.

  - Workspaces and members (owner, admin and member roles)
  - Shared queries in a workspace
  - Annotations (comments) on query results

Live presence is not implemented; clients poll the workspace endpoints instead.
"""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import ClaimsUser, get_current_user
from app.models.user import User
from app.core.database import get_db
from app.core.rate_limiter import limiter
from app.models.query import Query
from app.models.workspace import Annotation, SharedQuery, Workspace, WorkspaceMember

router = APIRouter(prefix="/workspaces", tags=["workspaces"])


class WorkspaceIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    description: str | None = None


class MemberIn(BaseModel):
    user_id: str = Field(..., description="User to add")
    role: str = Field("member", pattern="^(owner|admin|member)$")


class AnnotationIn(BaseModel):
    query_id: str | None = None
    comment: str = Field(..., min_length=1)


class ShareQueryIn(BaseModel):
    query_id: str = Field(..., description="Query to share into the workspace")


async def _get_workspace_or_403(db: AsyncSession, workspace_id: str, user: ClaimsUser) -> Workspace:
    ws = (await db.execute(select(Workspace).where(Workspace.id == workspace_id))).scalar_one_or_none()
    if ws is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workspace not found")
    # Owner always has access; others must be members
    if ws.owner_id != user.id:
        member = (
            await db.execute(
                select(WorkspaceMember).where(
                    WorkspaceMember.workspace_id == workspace_id,
                    WorkspaceMember.user_id == user.id,
                )
            )
        ).scalar_one_or_none()
        if member is None:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Not a workspace member")
    return ws


async def _require_admin(db: AsyncSession, workspace_id: str, user: ClaimsUser) -> Workspace:
    ws = await _get_workspace_or_403(db, workspace_id, user)
    if ws.owner_id == user.id:
        return ws
    member = (
        await db.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == user.id,
            )
        )
    ).scalar_one_or_none()
    if member is None or member.role not in ("owner", "admin"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin role required")
    return ws


@router.post("", summary="Create a workspace", status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
async def create_workspace(
    request: Request,
    payload: WorkspaceIn,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    ws = Workspace(name=payload.name, description=payload.description, owner_id=current_user.id)
    db.add(ws)
    await db.commit()
    await db.refresh(ws)
    return {"id": ws.id, "name": ws.name, "owner_id": ws.owner_id}


@router.get("", summary="List my workspaces")
@limiter.limit("60/minute")
async def list_workspaces(
    request: Request,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    owned = (
        (
            await db.execute(
                select(Workspace).where(Workspace.owner_id == current_user.id).order_by(Workspace.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    member_rows = (
        (
            await db.execute(
                select(Workspace)
                .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
                .where(WorkspaceMember.user_id == current_user.id, Workspace.owner_id != current_user.id)
            )
        )
        .scalars()
        .all()
    )
    seen = {w.id for w in owned}
    return {
        "owned": [{"id": w.id, "name": w.name, "description": w.description} for w in owned],
        "shared": [{"id": w.id, "name": w.name, "description": w.description} for w in member_rows if w.id not in seen],
    }


@router.post("/{workspace_id}/members", summary="Add a member (owner/admin only)", status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
async def add_member(
    request: Request,
    workspace_id: str,
    payload: MemberIn,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    ws = await _require_admin(db, workspace_id, current_user)
    # Only the workspace owner may grant the owner role
    if payload.role == "owner" and ws.owner_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Only the owner can grant the owner role")
    # Validate the target user exists (avoid FK violation -> 500)
    target = (await db.execute(select(User).where(User.id == payload.user_id))).scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    exists = (
        await db.execute(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == workspace_id,
                WorkspaceMember.user_id == payload.user_id,
            )
        )
    ).scalar_one_or_none()
    if exists:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="User is already a member")
    db.add(WorkspaceMember(workspace_id=workspace_id, user_id=payload.user_id, role=payload.role))
    await db.commit()
    return {"status": "added", "user_id": payload.user_id, "role": payload.role}


@router.get("/{workspace_id}/members", summary="List workspace members")
@limiter.limit("60/minute")
async def list_members(
    request: Request,
    workspace_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await _get_workspace_or_403(db, workspace_id, current_user)
    rows = (
        (await db.execute(select(WorkspaceMember).where(WorkspaceMember.workspace_id == workspace_id))).scalars().all()
    )
    return [{"user_id": m.user_id, "role": m.role} for m in rows]


@router.post("/{workspace_id}/annotations", summary="Annotate a query result", status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
async def add_annotation(
    request: Request,
    workspace_id: str,
    payload: AnnotationIn,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await _get_workspace_or_403(db, workspace_id, current_user)
    if payload.query_id:
        # M1: only the query's owner may annotate with it
        q = (
            await db.execute(select(Query).where(Query.id == payload.query_id, Query.user_id == current_user.id))
        ).scalar_one_or_none()
        if q is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query not found")
    ann = Annotation(
        workspace_id=workspace_id,
        query_id=payload.query_id,
        user_id=current_user.id,
        comment=payload.comment,
    )
    db.add(ann)
    await db.commit()
    await db.refresh(ann)
    return {"id": ann.id, "comment": ann.comment, "query_id": ann.query_id}


@router.post("/{workspace_id}/queries", summary="Share a query into the workspace", status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
async def share_query(
    request: Request,
    workspace_id: str,
    payload: ShareQueryIn,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Attach a query (and its result) to the workspace for the whole team."""
    await _get_workspace_or_403(db, workspace_id, current_user)
    # M1: only the query's owner may share it into a workspace
    q = (
        await db.execute(select(Query).where(Query.id == payload.query_id, Query.user_id == current_user.id))
    ).scalar_one_or_none()
    if q is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query not found")
    sq = SharedQuery(workspace_id=workspace_id, query_id=payload.query_id, user_id=current_user.id)
    db.add(sq)
    await db.commit()
    return {"status": "shared", "query_id": payload.query_id}


@router.get("/{workspace_id}/queries", summary="List shared queries in the workspace")
@limiter.limit("60/minute")
async def list_shared_queries(
    request: Request,
    workspace_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await _get_workspace_or_403(db, workspace_id, current_user)
    rows = (
        await db.execute(
            select(SharedQuery, Query)
            .join(Query, Query.id == SharedQuery.query_id)
            .where(SharedQuery.workspace_id == workspace_id)
            .order_by(SharedQuery.created_at.desc())
        )
    ).all()
    return [
        {
            "query_id": sq.query_id,
            "query_text": q.query_text,
            "shared_by": sq.user_id,
            "shared_at": sq.created_at.isoformat() if sq.created_at else None,
        }
        for sq, q in rows
    ]


@router.get("/{workspace_id}/annotations", summary="List workspace annotations")
@limiter.limit("60/minute")
async def list_annotations(
    request: Request,
    workspace_id: str,
    current_user: ClaimsUser = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await _get_workspace_or_403(db, workspace_id, current_user)
    rows = (
        (
            await db.execute(
                select(Annotation).where(Annotation.workspace_id == workspace_id).order_by(Annotation.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    return [
        {
            "id": a.id,
            "query_id": a.query_id,
            "user_id": a.user_id,
            "comment": a.comment,
            "created_at": a.created_at.isoformat(),
        }
        for a in rows
    ]
