"""Auth dependencies — stateless JWT verification only.

The main Tagarer app owns identity and issues JWTs; this service verifies
the signature (shared secret) and extracts claims. Verification stays
stateless. The only DB touch is an idempotent provisioning insert of the
user row (0 credits) on first sight of a `sub`, so FK-bound routes work.
"""

from dataclasses import dataclass

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.core.security import decode_token
from app.models.user import User

# auto_error=False so a missing header raises our own 401 (HTTPBearer's default is
# 403, which would stop a caller from telling "refresh your token" from "forbidden").
bearer_scheme = HTTPBearer(auto_error=False)

# User ids already provisioned by this process; skips the INSERT on repeat requests.
# Cross-process races are handled by ON CONFLICT DO NOTHING.
_provisioned_ids: set[str] = set()


@dataclass
class ClaimsUser:
    """Authenticated principal built from verified JWT claims."""

    id: str
    email: str | None = None
    full_name: str | None = None
    workspace_id: str | None = None
    role: str = "user"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> ClaimsUser:
    """Verify the bearer token and return the principal from its claims."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_token(credentials.credentials)
    if payload is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    # Refresh tokens must never be accepted as access tokens (if the issuer types them)
    if payload.get("type") not in (None, "access"):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token type")

    user_id = payload.get("sub") or payload.get("user_id")
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token missing user identity")

    user = ClaimsUser(
        id=str(user_id),
        email=payload.get("email"),
        full_name=payload.get("full_name") or payload.get("name"),
        workspace_id=payload.get("workspace_id"),
        role=payload.get("role", "user"),
    )
    if user.id not in _provisioned_ids:
        await _provision_user(db, user)
        _provisioned_ids.add(user.id)
    return user


async def _provision_user(db: AsyncSession, user: ClaimsUser) -> None:
    """Create the users row with 0 credits if missing. Idempotent."""
    stmt = (
        pg_insert(User)
        .values(
            id=user.id,
            email=user.email or f"{user.id}@users.invalid",
            full_name=user.full_name or user.email or "",
            is_active=True,
            credit_balance=0.0,
        )
        .on_conflict_do_nothing()
    )
    await db.execute(stmt)
    await db.commit()


def require_role(*roles: str):
    """Gate a route on the role claim issued by the main app."""

    def dependency(current_user: ClaimsUser = Depends(get_current_user)) -> ClaimsUser:
        if current_user.role not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")
        return current_user

    return dependency
