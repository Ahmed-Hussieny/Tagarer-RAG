"""Customers behind one gateway address must not use up each other's requests."""
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from starlette.requests import Request

from app.core.config import settings
from app.core.rate_limiter import caller, limiter


def _request(token="", address="172.18.0.1"):
    headers = [(b"authorization", f"Bearer {token}".encode())] if token else []
    return Request({"type": "http", "headers": headers, "client": (address, 1), "method": "GET", "path": "/"})


def _token(account, secret=None, minutes=5):
    return jwt.encode({"sub": account, "type": "access", "exp": datetime.now(UTC) + timedelta(minutes=minutes)},
                      secret or settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def test_each_account_has_its_own_allowance():
    assert caller(_request(_token("a"))) == caller(_request(_token("a", minutes=9), "10.0.0.9")) != caller(_request(_token("b")))


@pytest.mark.parametrize("token", ["", "garbage", _token("a", "another-secret-another-secret-another"), _token("a", minutes=-5)])
def test_an_unverified_caller_is_counted_by_address(token):
    assert caller(_request(token)) == "172.18.0.1"


async def test_one_busy_customer_does_not_stop_the_next(client, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr("app.api.chat.precheck_query_credits", AsyncMock(return_value="Insufficient credits"))
    monkeypatch.setattr("app.api.deps._provision_user", AsyncMock())
    monkeypatch.setattr(limiter, "enabled", True)
    limiter.reset()

    async def ask(account):
        return (await client.post("/api/v1/chat/ask", headers={"Authorization": f"Bearer {_token(account)}"}, json={"message": "x"})).status_code

    first = [await ask("busy") for _ in range(21)]
    assert first == [402] * 20 + [429] and await ask("next") == 402
    limiter.reset()
