"""W1B hardening: fail-closed config, JWT exp/sub, user provisioning, headers, readiness."""

import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
import jwt
from pydantic import ValidationError

from app.api import deps
from app.api.deps import get_current_user
from app.core.config import Settings, settings
from app.core.security import decode_token
from app.main import app


class _Creds:
    def __init__(self, token: str):
        self.credentials = token


def _token(claims: dict) -> str:
    return jwt.encode(claims, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def _claims(sub: str) -> dict:
    return {
        "sub": sub,
        "email": f"{sub}@tagarer.app",
        "role": "user",
        "type": "access",
        "exp": datetime.now(UTC) + timedelta(hours=1),
    }


class TestFailClosedConfig:
    def test_environment_defaults_to_production(self):
        assert Settings.model_fields["ENVIRONMENT"].default == "production"

    def test_missing_environment_refuses_placeholder_secret(self, monkeypatch):
        monkeypatch.delenv("ENVIRONMENT", raising=False)
        with pytest.raises(ValidationError):
            Settings(_env_file=None)

    def test_default_db_password_rejected_outside_development(self):
        with pytest.raises(ValidationError):
            Settings(ENVIRONMENT="production", JWT_SECRET_KEY="a" * 48)

    def test_default_db_password_allowed_in_development(self):
        assert Settings(ENVIRONMENT="development").POSTGRES_PASSWORD == "changeme"


class TestJwtClaims:
    def test_token_without_exp_rejected(self):
        claims = _claims("u-noexp")
        claims.pop("exp")
        assert decode_token(_token(claims)) is None

    def test_token_without_sub_rejected(self):
        claims = _claims("u-nosub")
        claims.pop("sub")
        assert decode_token(_token(claims)) is None

    async def test_get_current_user_maps_missing_exp_to_401(self):
        claims = _claims("u-noexp-dep")
        claims.pop("exp")
        with pytest.raises(HTTPException) as exc:
            await get_current_user(credentials=_Creds(_token(claims)), db=AsyncMock())
        assert exc.value.status_code == 401


class TestUserProvisioning:
    async def test_unknown_sub_is_provisioned_with_zero_credits(self):
        db = AsyncMock()
        sub = str(uuid.uuid4())
        user = await get_current_user(credentials=_Creds(_token(_claims(sub))), db=db)
        assert user.id == sub
        db.execute.assert_awaited_once()
        db.commit.assert_awaited_once()
        compiled = str(db.execute.await_args.args[0].compile(compile_kwargs={"literal_binds": True}))
        assert "ON CONFLICT" in compiled and "DO NOTHING" in compiled

    async def test_repeat_request_skips_insert(self):
        db = AsyncMock()
        sub = str(uuid.uuid4())
        await get_current_user(credentials=_Creds(_token(_claims(sub))), db=db)
        await get_current_user(credentials=_Creds(_token(_claims(sub))), db=db)
        db.execute.assert_awaited_once()
        assert sub in deps._provisioned_ids


class TestSecurityHeaders:
    async def test_headers_present_on_responses(self, client):
        r = await client.get("/health")
        assert r.status_code == 200
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert r.headers["X-Frame-Options"] == "DENY"
        assert r.headers["Referrer-Policy"] == "no-referrer"
        assert r.headers["Content-Security-Policy"] == "default-src 'none'; frame-ancestors 'none'"
        assert "max-age=" in r.headers["Strict-Transport-Security"]


class TestDocsGating:
    @pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
    async def test_docs_endpoints_hidden_outside_development(self, client, path):
        r = await client.get(path)
        assert r.status_code == 404


class TestReadiness:
    async def test_ready_when_db_and_redis_up(self, client, monkeypatch):
        import app.main as main

        monkeypatch.setattr(main, "_check_db", AsyncMock(return_value=None))
        monkeypatch.setattr(main, "_check_redis", AsyncMock(return_value=None))
        r = await client.get("/health/ready")
        assert r.status_code == 200

    async def test_503_when_db_down(self, client, monkeypatch):
        import app.main as main

        def broken_session():
            raise OSError("connection refused")

        monkeypatch.setattr(main, "async_session", broken_session)
        monkeypatch.setattr(main, "_check_redis", AsyncMock(return_value=None))
        r = await client.get("/health/ready")
        assert r.status_code == 503
        assert r.json() == {"status": "unavailable", "failed": ["database"]}

    async def test_503_when_redis_down(self, client, monkeypatch):
        import app.main as main

        monkeypatch.setattr(main, "_check_db", AsyncMock(return_value=None))
        monkeypatch.setattr(main, "_check_redis", AsyncMock(side_effect=OSError("down")))
        r = await client.get("/health/ready")
        assert r.status_code == 503
        assert r.json()["failed"] == ["redis"]


def test_app_docs_disabled_under_test_env():
    assert app.docs_url is None and app.redoc_url is None and app.openapi_url is None
