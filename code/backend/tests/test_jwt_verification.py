"""Tests for stateless JWT verification (tokens issued by the main Tagarer app).

Covers: valid tokens, bad signatures, expiry, missing identity, refresh-token
rejection, role claim extraction, and require_role gating.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
import jwt

from app.api.deps import ClaimsUser, get_current_user, require_role
from app.core.config import settings
from app.core.security import decode_token


def _make_token(claims: dict, secret: str | None = None) -> str:
    return jwt.encode(
        claims,
        secret if secret is not None else settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )


def _valid_clauses() -> dict:
    return {
        "sub": "user-123",
        "email": "dev@tagarer.app",
        "full_name": "Dev User",
        "workspace_id": "ws-1",
        "role": "user",
        "type": "access",
        "exp": datetime.now(UTC) + timedelta(hours=1),
    }


class _Creds:
    def __init__(self, token: str):
        self.credentials = token


class TestDecodeToken:
    def test_valid_token_returns_claims(self):
        payload = decode_token(_make_token(_valid_clauses()))
        assert payload is not None
        assert payload["sub"] == "user-123"

    def test_bad_signature_returns_none(self):
        token = _make_token(_valid_clauses(), secret="wrong-secret")
        assert decode_token(token) is None

    def test_expired_token_returns_none(self):
        claims = _valid_clauses()
        claims["exp"] = datetime.now(UTC) - timedelta(minutes=1)
        assert decode_token(_make_token(claims)) is None

    def test_garbage_returns_none(self):
        assert decode_token("not.a.jwt") is None


class TestGetCurrentUser:
    async def _dep(self, token: str) -> ClaimsUser:
        # get_current_user takes the bearer credentials and a DB session (for provisioning)
        return await get_current_user(credentials=_Creds(token), db=AsyncMock())  # type: ignore[arg-type]

    async def test_valid_token_builds_principal(self):
        user = await self._dep(_make_token(_valid_clauses()))
        assert user.id == "user-123"
        assert user.email == "dev@tagarer.app"
        assert user.workspace_id == "ws-1"
        assert user.role == "user"
        assert user.is_admin is False

    async def test_missing_token_raises_401(self):
        with pytest.raises(HTTPException) as exc:
            await self._dep("")
        assert exc.value.status_code == 401

    async def test_absent_authorization_header_raises_401(self):
        # HTTPBearer(auto_error=False) hands us None; the caller must see 401,
        # not FastAPI's default 403, so it knows to refresh the token.
        with pytest.raises(HTTPException) as exc:
            await get_current_user(credentials=None, db=AsyncMock())
        assert exc.value.status_code == 401

    async def test_invalid_signature_raises_401(self):
        with pytest.raises(HTTPException) as exc:
            await self._dep(_make_token(_valid_clauses(), secret="nope"))
        assert exc.value.status_code == 401

    async def test_missing_sub_raises_401(self):
        claims = _valid_clauses()
        claims.pop("sub")
        with pytest.raises(HTTPException) as exc:
            await self._dep(_make_token(claims))
        assert exc.value.status_code == 401

    async def test_refresh_token_rejected(self):
        claims = _valid_clauses()
        claims["type"] = "refresh"
        with pytest.raises(HTTPException) as exc:
            await self._dep(_make_token(claims))
        assert exc.value.status_code == 401

    async def test_admin_role_claim(self):
        claims = _valid_clauses()
        claims["role"] = "admin"
        user = await self._dep(_make_token(claims))
        assert user.is_admin is True

    async def test_default_role_is_user(self):
        claims = _valid_clauses()
        claims.pop("role")
        user = await self._dep(_make_token(claims))
        assert user.role == "user"


class TestRequireRole:
    def test_admin_passes(self):
        admin = ClaimsUser(id="u1", role="admin")
        result = require_role("admin")(current_user=admin)
        assert result is admin

    def test_non_admin_gets_403(self):
        user = ClaimsUser(id="u1", role="user")
        with pytest.raises(HTTPException) as exc:
            require_role("admin")(current_user=user)
        assert exc.value.status_code == 403
